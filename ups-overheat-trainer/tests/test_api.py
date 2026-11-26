"""HTTP 端到端测试：真实 uvicorn 线程 + urllib，不引入 httpx 依赖。"""

import json
import socket
import time
import urllib.request
import urllib.error

import numpy as np
import uvicorn
import unittest

from app.main import app


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class ApiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.port = free_port()
        config = uvicorn.Config(
            app, host="127.0.0.1", port=cls.port, log_level="warning"
        )
        cls.server = uvicorn.Server(config)
        import threading

        cls.thread = threading.Thread(target=cls.server.run, daemon=True)
        cls.thread.start()
        deadline = time.time() + 15
        while time.time() < deadline:
            try:
                urllib.request.urlopen(f"http://127.0.0.1:{cls.port}/api/dataset", timeout=1)
                return
            except Exception:
                time.sleep(0.2)
        raise RuntimeError("测试服务器未在 15s 内就绪")

    @classmethod
    def tearDownClass(cls):
        cls.server.should_exit = True

    def _get(self, path):
        with urllib.request.urlopen(
            f"http://127.0.0.1:{self.port}{path}", timeout=10
        ) as r:
            return r.status, json.loads(r.read())

    def _post(self, path, payload):
        req = urllib.request.Request(
            f"http://127.0.0.1:{self.port}{path}",
            data=json.dumps(payload).encode(),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=10) as r:
                return r.status, json.loads(r.read())
        except urllib.error.HTTPError as e:
            return e.code, json.loads(e.read())

    def test_full_flow_with_out_of_order_polling(self):
        status, info = self._get("/api/dataset")
        self.assertEqual(status, 200)
        self.assertEqual(len(info["feature_names"]), 6)
        self.assertGreater(info["n_train"], info["n_val"])

        status, created = self._post(
            "/api/train",
            {"max_epochs": 12, "val_delay": 0.15, "jitter": True, "lr": 3.0},
        )
        self.assertEqual(status, 200)
        sid = created["session_id"]

        # 训练中重复发起应被 409 拒绝
        status2, _ = self._post(
            "/api/train", {"max_epochs": 5, "val_delay": 0.0}
        )
        self.assertEqual(status2, 409)

        # 轮询直到结束，并确认进度状态机合法
        saw_returned = False
        final = None
        deadline = time.time() + 60
        valid_states = {
            "pending", "training", "validating", "returned", "pruned",
            "judged", "ignored", "cancelled",
        }
        while time.time() < deadline:
            _, snap = self._get(f"/api/sessions/{sid}")
            for ep in snap["epochs"]:
                self.assertIn(ep["state"], valid_states)
                if ep["state"] == "returned":
                    saw_returned = True
            final = snap
            if snap["status"] in ("early_stopped", "completed", "failed"):
                break
            time.sleep(0.05)

        self.assertIn(final["status"], ("early_stopped", "completed"))
        self.assertLessEqual(final["peak_in_flight"], 3)
        self.assertTrue(saw_returned, "轮询期间应能观察到 returned（乱序/待判定）状态")
        self.assertIsNotNone(final["best_epoch"])

        # 下载权重并校验 npz 内容
        with urllib.request.urlopen(
            f"http://127.0.0.1:{self.port}/api/sessions/{sid}/weights", timeout=10
        ) as r:
            self.assertEqual(r.status, 200)
            data = r.read()
            self.assertIn("attachment", r.headers["Content-Disposition"])
        bundle = np.load(__import__("io").BytesIO(data), allow_pickle=True)
        self.assertEqual(bundle["weights"].shape, (7,))
        self.assertEqual(int(bundle["best_epoch"]), final["best_epoch"])
        self.assertAlmostEqual(
            float(bundle["best_val_loss"]), final["best_val_loss"], places=10
        )
        self.assertEqual(str(bundle["status"]), final["status"])

    def _wait_done(self, sid, deadline_s=60):
        deadline = time.time() + deadline_s
        final = None
        while time.time() < deadline:
            _, snap = self._get(f"/api/sessions/{sid}")
            final = snap
            if snap["status"] in ("early_stopped", "completed", "failed"):
                return snap
            time.sleep(0.05)
        raise AssertionError(f"会话 {sid} 未在 {deadline_s}s 内结束")

    def _download_weights(self, sid):
        with urllib.request.urlopen(
            f"http://127.0.0.1:{self.port}/api/sessions/{sid}/weights", timeout=10
        ) as r:
            self.assertEqual(r.status, 200)
            data = r.read()
        return np.load(__import__("io").BytesIO(data), allow_pickle=True)

    def test_full_and_pruned_modes_end_to_end(self):
        """同配置下完整/剪枝两种验证：早停轮、最佳轮、下载权重一致。"""
        params = {"max_epochs": 14, "val_delay": 0.02, "jitter": False, "lr": 3.0}

        _, full_resp = self._post("/api/train", {**params, "val_mode": "full"})
        full_sid = full_resp["session_id"]
        full = self._wait_done(full_sid)
        self.assertEqual(full["val_mode"], "full")
        full_bundle = self._download_weights(full_sid)

        _, pruned_resp = self._post(
            "/api/train", {**params, "val_mode": "pruned", "val_segments": 8}
        )
        pruned_sid = pruned_resp["session_id"]
        pruned = self._wait_done(pruned_sid)
        self.assertEqual(pruned["val_mode"], "pruned")
        self.assertEqual(pruned["val_segments"], 8)
        pruned_bundle = self._download_weights(pruned_sid)

        # 需求硬性要求：两种方式结论一致
        self.assertEqual(pruned["status"], full["status"])
        self.assertEqual(pruned["best_epoch"], full["best_epoch"])
        self.assertAlmostEqual(pruned["best_val_loss"], full["best_val_loss"], places=12)
        np.testing.assert_array_equal(
            pruned_bundle["weights"], full_bundle["weights"]
        )
        self.assertEqual(
            int(pruned_bundle["best_epoch"]), int(full_bundle["best_epoch"])
        )
        # 截断位置受并发调度影响（属正常），这里只校验字段自洽；
        # 确定性截断行为由 test_engine 的串行用例覆盖
        self.assertGreaterEqual(pruned["n_pruned"], 0)
        for ep in pruned["epochs"]:
            self.assertIn("validated_count", ep)
            self.assertIn("pruned", ep)
            if ep["state"] == "judged" and ep["pruned"]:
                self.assertLess(ep["validated_count"], ep["total_val_count"])
                self.assertIsNone(ep["val_loss"])
            if ep["state"] == "judged" and not ep["pruned"]:
                self.assertEqual(ep["validated_count"], ep["total_val_count"])
        self.assertEqual(str(pruned_bundle["val_mode"]), "pruned")
        self.assertEqual(int(pruned_bundle["n_pruned"]), pruned["n_pruned"])

    def test_invalid_val_mode_rejected(self):
        status, body = self._post(
            "/api/train", {"max_epochs": 5, "val_delay": 0.0, "val_mode": "bogus"}
        )
        self.assertEqual(status, 422)
        self.assertIn("val_mode", str(body))

    def test_running_weights_download_rejected(self):
        _, created = self._post(
            "/api/train", {"max_epochs": 10, "val_delay": 0.2, "jitter": True}
        )
        sid = created["session_id"]
        try:
            urllib.request.urlopen(
                f"http://127.0.0.1:{self.port}/api/sessions/{sid}/weights", timeout=5
            )
            self.fail("训练中下载权重应被拒绝")
        except urllib.error.HTTPError as e:
            self.assertEqual(e.code, 409)
        # 等它结束，避免会话残留影响其它用例
        deadline = time.time() + 60
        while time.time() < deadline:
            _, snap = self._get(f"/api/sessions/{sid}")
            if snap["status"] in ("early_stopped", "completed", "failed"):
                break
            time.sleep(0.1)


if __name__ == "__main__":
    unittest.main(verbosity=2)
