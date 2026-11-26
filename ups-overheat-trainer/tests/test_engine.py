"""训练引擎规则测试：乱序返回、并发上限、早停、并列取最早、忽略规则。"""

import asyncio
import unittest
from unittest import mock

import numpy as np

from app import engine, model


def make_session(
    max_epochs=8, val_delay=0.0, jitter=False, lr=1.5, seed=7,
    val_mode=engine.FULL, val_segments=engine.DEFAULT_VAL_SEGMENTS,
):
    cfg = engine.TrainConfig(
        max_epochs=max_epochs, val_delay=val_delay, jitter=jitter, lr=lr,
        seed=seed, val_mode=val_mode, val_segments=val_segments,
    )
    return engine.new_session(cfg, model.build_dataset(seed=seed))


def async_run(coro):
    return asyncio.run(coro)


class EngineRuleTests(unittest.TestCase):
    def test_out_of_order_return_but_judged_in_epoch_order(self):
        """乱序返回：后轮先返回时只能停在 returned，判定严格按轮号。"""
        session = make_session(max_epochs=6)
        # 轮号越大延迟越短 -> 后轮先返回
        delays = {1: 0.18, 2: 0.15, 3: 0.12, 4: 0.09, 5: 0.06, 6: 0.03}
        observed_out_of_order = False

        orig_validate_bce = model.bce_loss

        async def main():
            nonlocal observed_out_of_order
            task = asyncio.create_task(
                engine.run_session(session, delay_fn=lambda e: delays[e])
            )
            # 在运行过程中观察是否出现“后轮 returned 而前轮仍未 judged”
            while not task.done():
                await asyncio.sleep(0.005)
                returned = {
                    r.epoch for r in session.records if r.state == engine.RETURNED
                }
                judged = {
                    r.epoch for r in session.records if r.state == engine.JUDGED
                }
                for ep in returned:
                    earlier = set(range(1, ep))
                    if earlier - judged:
                        observed_out_of_order = True
            await task

        async_run(main())
        self.assertTrue(
            observed_out_of_order, "应能观察到验证结果乱序返回（returned 先于前轮判定）"
        )
        # 所有进入判定的轮次，judged_at 必须按轮号单调
        judged_records = [r for r in session.records if r.state == engine.JUDGED]
        times = [r.judged_at for r in judged_records]
        self.assertEqual(times, sorted(times))
        self.assertEqual([r.epoch for r in judged_records], list(range(1, len(judged_records) + 1)))

    def test_in_flight_never_exceeds_three(self):
        session = make_session(max_epochs=10, val_delay=0.05, jitter=True)
        async_run(engine.run_session(session))
        self.assertLessEqual(session.peak_in_flight, engine.MAX_IN_FLIGHT)
        self.assertEqual(session.peak_in_flight, engine.MAX_IN_FLIGHT)

    def test_early_stop_with_scripted_losses(self):
        """脚本化验证损失：0.9,0.8,0.85,0.87 -> 第4轮后连续2轮未刷新，早停。"""
        session = make_session(max_epochs=8)
        scripted = {1: 0.9, 2: 0.8, 3: 0.85, 4: 0.87, 5: 0.5, 6: 0.4}
        ds = session.dataset
        call_log = {"n": 0}

        def fake_val_loss(w, X, y):
            # train_step 已被 mock，这里只有验证集调用；取消前可能多调，给 inf
            if X is ds.X_val:
                call_log["n"] += 1
                return scripted.get(call_log["n"], float("inf"))
            return 0.7

        def fake_train_step(w, X, y, lr):
            return w.copy(), 0.7

        with mock.patch.object(model, "bce_loss", side_effect=fake_val_loss), \
             mock.patch.object(model, "train_step", side_effect=fake_train_step):
            async_run(engine.run_session(session, delay_fn=lambda e: 0.01))

        self.assertEqual(session.status, "early_stopped")
        self.assertEqual(session.best_epoch, 2)
        self.assertAlmostEqual(session.best_val_loss, 0.8)
        judged = [r.epoch for r in session.records if r.state == engine.JUDGED]
        self.assertEqual(judged, [1, 2, 3, 4])
        # 触发轮（4）之后的结果必须全部忽略，即使 5/6 的脚本损失更低
        later = [r for r in session.records if r.epoch > 4]
        self.assertTrue(later)
        self.assertTrue(all(r.state in (engine.IGNORED, engine.CANCELLED) for r in later))
        self.assertTrue(all("忽略" in r.note or "未发起" in r.note for r in later))

    def test_tie_keeps_earliest_epoch(self):
        """最低损失并列时取最早轮：0.5,0.5,0.6,0.7 -> 最佳为第1轮。"""
        session = make_session(max_epochs=6)
        ds = session.dataset
        scripted = iter([0.5, 0.5, 0.6, 0.7, 0.4, 0.3])

        def fake_val_loss(w, X, y):
            if X is ds.X_val:
                return next(scripted)
            return 0.7

        with mock.patch.object(model, "bce_loss", side_effect=fake_val_loss), \
             mock.patch.object(
                 model, "train_step",
                 side_effect=lambda w, X, y, lr: (w.copy(), 0.7),
             ):
            async_run(engine.run_session(session, delay_fn=lambda e: 0.01))

        self.assertEqual(session.status, "early_stopped")
        self.assertEqual(session.best_epoch, 1)
        self.assertAlmostEqual(session.best_val_loss, 0.5)

    def test_completed_when_loss_keeps_falling(self):
        """损失一直刷新 -> 跑满最后一轮，正常 completed。"""
        session = make_session(max_epochs=5)
        ds = session.dataset
        scripted = iter([0.9, 0.8, 0.7, 0.6, 0.5])

        def fake_val_loss(w, X, y):
            if X is ds.X_val:
                return next(scripted)
            return 0.7

        with mock.patch.object(model, "bce_loss", side_effect=fake_val_loss), \
             mock.patch.object(
                 model, "train_step",
                 side_effect=lambda w, X, y, lr: (w.copy(), 0.7),
             ):
            async_run(engine.run_session(session, delay_fn=lambda e: 0.01))

        self.assertEqual(session.status, "completed")
        self.assertEqual(session.best_epoch, 5)
        self.assertTrue(
            all(r.state == engine.JUDGED for r in session.records)
        )

    def test_unjudged_window_structurally_bounded(self):
        """信号量按判定释放：任意时刻“已发起未判定”轮次数恒 <= 3（含 returned）。"""

        async def scenario(delay, jitter, max_epochs):
            session = make_session(
                max_epochs=max_epochs, val_delay=delay, jitter=jitter
            )
            task = asyncio.create_task(engine.run_session(session))
            max_window = 0
            observed_returned = False
            while not task.done():
                await asyncio.sleep(0.002)
                window = [
                    r.epoch
                    for r in session.records
                    if r.state in (
                        engine.TRAINING, engine.VALIDATING, engine.RETURNED
                    )
                ]
                max_window = max(max_window, len(window))
                if any(r.state == engine.RETURNED for r in session.records):
                    observed_returned = True
                self.assertLessEqual(len(window), engine.MAX_IN_FLIGHT)
            await task
            return session, max_window, observed_returned

        # 高延迟让轮次大量停留在 validating/returned，压力最大
        session, max_window, observed_returned = async_run(
            scenario(delay=0.5, jitter=False, max_epochs=12)
        )
        self.assertEqual(max_window, engine.MAX_IN_FLIGHT)
        self.assertIn(session.status, ("early_stopped", "completed"))
        # 抖动场景同样成立
        session2, max_window2, observed_returned2 = async_run(
            scenario(delay=0.3, jitter=True, max_epochs=10)
        )
        self.assertLessEqual(max_window2, engine.MAX_IN_FLIGHT)
        self.assertTrue(observed_returned or observed_returned2)
        # 结束后所有空位必须归还，无信号量泄漏
        self.assertEqual(session._semaphore._value, engine.MAX_IN_FLIGHT)
        self.assertEqual(session2._semaphore._value, engine.MAX_IN_FLIGHT)

    def test_fuzz_many_configs_never_breaks_invariants(self):
        """随机配置模糊测试：无挂起、无信号量泄漏、并发恒 <=3、状态机自洽。"""

        async def run_one(seed):
            rng = __import__("random").Random(seed)
            session = make_session(
                max_epochs=rng.randint(1, 25),
                val_delay=rng.choice([0.0, 0.01, 0.05, 0.2]),
                jitter=rng.choice([True, False]),
                lr=rng.choice([0.3, 1.1, 1.5, 3.0, 8.0, 20.0]),
                seed=seed,
            )
            task = asyncio.create_task(engine.run_session(session))
            while not task.done():
                await asyncio.sleep(0.002)
                window = sum(
                    r.state in (
                        engine.TRAINING, engine.VALIDATING, engine.RETURNED
                    )
                    for r in session.records
                )
                assert window <= engine.MAX_IN_FLIGHT
            await task
            assert session._semaphore._value == engine.MAX_IN_FLIGHT
            assert session.status in (
                "early_stopped", "completed"
            ), session.status
            # 终态只能是 judged / ignored / cancelled
            assert all(
                r.state in (
                    engine.JUDGED, engine.IGNORED, engine.CANCELLED
                )
                for r in session.records
            )
            if session.best_epoch is not None:
                judged = [r.epoch for r in session.records if r.state == engine.JUDGED]
                assert session.best_epoch in judged
                # 最佳轮确实是判定范围内损失最低（并列最早）
                judged_losses = {
                    r.epoch: r.val_loss
                    for r in session.records
                    if r.state == engine.JUDGED
                }
                earliest_min = min(judged_losses, key=lambda e: (judged_losses[e], e))
                assert earliest_min == session.best_epoch

        for seed in range(30):
            async_run(run_one(seed))

    def test_real_dataset_early_stop_demo_and_weights(self):
        """内置 UPS 样本 + 大学习率：应实际触发早停，且最佳权重可用、准确率合理。"""
        session = make_session(max_epochs=20, val_delay=0.0, jitter=False, lr=3.0)
        async_run(engine.run_session(session))
        self.assertEqual(session.status, "early_stopped")
        self.assertIsNotNone(session.best_weights)
        self.assertEqual(session.best_weights.shape, (7,))
        acc = model.accuracy(
            session.best_weights, session.dataset.X_val, session.dataset.y_val
        )
        self.assertGreater(acc, 0.8)
        # 最佳轮属于判定范围
        judged_epochs = [r.epoch for r in session.records if r.state == engine.JUDGED]
        self.assertIn(session.best_epoch, judged_epochs)


class PrunedValidationTests(unittest.TestCase):
    """分段剪枝验证：下界判定、截断语义、与完整验证的等价性。"""

    def test_lower_bound_math_and_terms_path(self):
        """下界 = 已验损失和 / 总样本数；bce_terms 均值与 bce_loss 一致。"""
        ds = model.build_dataset(seed=7)
        w = model.initial_weights(ds.X_val.shape[1])
        terms = model.bce_terms(w, ds.X_val, ds.y_val)
        self.assertEqual(terms.shape, (ds.n_val,))
        self.assertTrue(np.all(terms >= 0.0))  # BCE 逐项非负是截断前提
        self.assertAlmostEqual(float(terms.mean()), model.bce_loss(w, ds.X_val, ds.y_val))
        self.assertAlmostEqual(
            engine.lower_bound_mean(float(terms.sum()), ds.n_val),
            float(terms.mean()),
        )
        # 只验前 m 个时，下界不应高于真实整集均值（剩余项非负）
        m = ds.n_val // 2
        partial_sum = float(terms[:m].sum())
        self.assertLessEqual(
            engine.lower_bound_mean(partial_sum, ds.n_val),
            float(terms.mean()) + 1e-15,
        )

    def _run_scripted(self, val_mode, scripted_losses, *, val_segments=4,
                      max_epochs=6, delay=0.0):
        """串行（并发位=1）跑脚本化逐样本 BCE，返回 session 与逐轮 terms 调用序列。"""
        session = make_session(
            max_epochs=max_epochs, lr=0.5, val_mode=val_mode,
            val_segments=val_segments,
        )
        ds = session.dataset
        n_val = ds.n_val
        # 每轮整集等损 -> 段内逐项等于目标值，均值即脚本损失
        per_epoch_terms = [
            np.full(n_val, loss, dtype=np.float64) for loss in scripted_losses
        ]
        epoch_box = {"i": 0}

        def fake_terms(w, X, y):
            return per_epoch_terms[epoch_box["i"]][: X.shape[0]]

        # 用延迟函数在每轮验证开始前推进轮次盒（delay_fn 只在验证协程内调用一次）
        def delay_fn(epoch):
            epoch_box["i"] = epoch - 1
            return delay

        with mock.patch.object(engine, "MAX_IN_FLIGHT", 1), \
             mock.patch.object(model, "bce_terms", side_effect=fake_terms), \
             mock.patch.object(
                 model, "train_step",
                 side_effect=lambda w, X, y, lr: (w.copy(), 0.7),
             ):
            async_run(engine.run_session(session, delay_fn=delay_fn))
        return session, per_epoch_terms

    def test_full_and_pruned_equivalent_on_scripted_losses(self):
        """同一脚本序列：剪枝/完整验证的早停轮、最佳轮、损失与判定集合一致。"""
        # 0.9(首) -> 0.8 刷新 -> 0.85 未刷新 -> 0.82 仍未刷新 -> 第4轮后早停
        losses = [0.9, 0.8, 0.85, 0.82, 0.5, 0.4]
        full, _ = self._run_scripted(engine.FULL, losses)
        pruned, _ = self._run_scripted(engine.PRUNED, losses)

        self.assertEqual(full.status, "early_stopped")
        self.assertEqual(pruned.status, "early_stopped")
        self.assertEqual(pruned.best_epoch, full.best_epoch)
        self.assertEqual(pruned.best_epoch, 2)
        self.assertAlmostEqual(pruned.best_val_loss, full.best_val_loss)
        self.assertAlmostEqual(pruned.best_val_loss, 0.8)
        full_judged = [r.epoch for r in full.records if r.state == engine.JUDGED]
        pruned_judged = [r.epoch for r in pruned.records if r.state == engine.JUDGED]
        self.assertEqual(pruned_judged, full_judged)
        self.assertEqual(pruned_judged, [1, 2, 3, 4])
        # 判定轮的整集损失逐位一致
        for ep in full_judged:
            self.assertAlmostEqual(
                pruned.records[ep - 1].val_loss, full.records[ep - 1].val_loss
            )

    def test_pruning_skips_remaining_samples_and_counts_one_stale(self):
        """下界达到阈值即截断：截断轮无整集损失、计一次未刷新、不能成为最佳轮。"""
        # n_val=126、4 段 -> 每段 32 个；轮3目标 0.85，已判最低 0.8：
        # 第1段后下界 = 0.85*32/126 ≈ 0.216 < 0.8 不截断；全验完才判（等损构造）。
        # 为稳定触发截断，单独构造一个“段均值远高于阈值”的逐样本序列。
        session = make_session(max_epochs=4, lr=0.5, val_mode=engine.PRUNED,
                               val_segments=4)
        ds = session.dataset
        n_val = ds.n_val
        seg = engine._segment_size(n_val, 4)

        # 轮1：全 0.8（首判最低 0.8）；轮2：全 0.7（刷新到 0.7）；
        # 轮3/轮4：每项 2.0 -> 第2段后下界 = 2.0*(2*seg)/n_val = 4/3.15 ≈ 1.27 > 0.7
        high_terms = np.full(n_val, 2.0, dtype=np.float64)
        terms_by_epoch = {
            1: np.full(n_val, 0.8), 2: np.full(n_val, 0.7),
            3: high_terms, 4: high_terms,
        }
        box = {"i": 0}

        def fake_terms(w, X, y):
            return terms_by_epoch[box["i"] + 1][: X.shape[0]]

        def delay_fn(epoch):
            box["i"] = epoch - 1
            return 0.0

        with mock.patch.object(engine, "MAX_IN_FLIGHT", 1), \
             mock.patch.object(model, "bce_terms", side_effect=fake_terms), \
             mock.patch.object(
                 model, "train_step",
                 side_effect=lambda w, X, y, lr: (w.copy(), 0.7),
             ):
            async_run(engine.run_session(session, delay_fn=delay_fn))

        rec3 = session.records[2]
        self.assertTrue(rec3.pruned)
        self.assertEqual(rec3.state, engine.JUDGED)  # 截断轮同样进入判定
        self.assertIsNone(rec3.val_loss)            # 不把部分损失当整集结果
        self.assertEqual(rec3.validated_count, 2 * seg)  # 第2段后下界超阈值
        self.assertEqual(rec3.total_val_count, n_val)
        self.assertEqual(session.best_epoch, 2)
        self.assertAlmostEqual(session.best_val_loss, 0.7)

        # 第 4 轮同样必被截断：连续两次未刷新 -> 早停在第 4 轮
        rec4 = session.records[3]
        self.assertTrue(rec4.pruned)
        self.assertEqual(rec4.validated_count, 2 * seg)
        self.assertEqual(session.status, "early_stopped")
        # 第3、4轮均为有效判定的截断轮，各计一次未刷新
        self.assertEqual(session.stale_streak, 2)
        self.assertEqual(session.n_pruned, 2)
        self.assertIn("连续 2 轮", session.stop_reason)

    def test_pruning_threshold_only_uses_judged_best(self):
        """已 returned 未判定的低损失不得作为截断阈值（确定性脚本场景）。

        构造：轮3 的损失（0.5）先 returned 但轮2 延迟长、未判定；此时轮4
        验证。若错误地把未判定的 0.5 当阈值，轮4 会在第 3 段截断；正确实现
        只用已判定最低 0.9，应在第 4 段才截断。
        """
        n_val = model.build_dataset(seed=7).n_val  # 126；5 段 -> 每段 26
        session = make_session(max_epochs=6, lr=0.5, val_mode=engine.PRUNED,
                               val_segments=5)
        ds = session.dataset
        self.assertEqual(n_val, ds.n_val)
        seg = engine._segment_size(n_val, 5)
        self.assertEqual(seg, 26)

        scripted = {
            1: np.full(n_val, 0.9),
            2: np.full(n_val, 0.8),   # 长延迟：晚判定
            3: np.full(n_val, 0.5),   # 早返回、低损失，但在轮4 验证期间仍未判定
            4: np.full(n_val, 1.2),   # 见方法文档：用截断段数区分阈值来源
            5: np.full(n_val, 2.0),
            6: np.full(n_val, 2.0),
        }

        def fake_terms(w, X, y):
            epoch = int(round(float(w[0])))  # 权重标记即轮号
            return scripted[epoch][: X.shape[0]]

        def fake_train_step(w, X, y, lr):
            # 标记 +1：同轮的两次调用输入相同，输出标记一致，与并发交错无关
            w2 = w.copy()
            w2[0] = w[0] + 1.0
            return w2, 0.7

        delays = {1: 0.05, 2: 0.25, 3: 0.02, 4: 0.01, 5: 0.01, 6: 0.01}
        with mock.patch.object(model, "bce_terms", side_effect=fake_terms), \
             mock.patch.object(model, "train_step", side_effect=fake_train_step):
            async_run(engine.run_session(session, delay_fn=lambda e: delays[e]))

        rec3, rec4 = session.records[2], session.records[3]
        # 轮3 整集损失齐备且最终正常判定（刷新最低），从未被当作截断阈值
        self.assertAlmostEqual(rec3.val_loss, 0.5)
        self.assertEqual(rec3.state, engine.JUDGED)
        # 轮4 在轮3 未判定期间验证：正确阈值 0.9 -> 第 4 段（104 样本）才截断；
        # 若误用未判定的 0.5，会在第 3 段（78 样本）截断
        self.assertTrue(rec4.pruned)
        self.assertEqual(rec4.validated_count, 4 * seg)  # 104
        self.assertIsNone(rec4.val_loss)

        self.assertEqual(session.status, "early_stopped")
        self.assertEqual(session.best_epoch, 3)
        self.assertAlmostEqual(session.best_val_loss, 0.5)
        judged = [r.epoch for r in session.records if r.state == engine.JUDGED]
        self.assertEqual(judged, [1, 2, 3, 4, 5])
        self.assertEqual(session.n_pruned, 2)
        for r in session.records:
            if r.pruned:
                self.assertNotEqual(r.epoch, session.best_epoch)

    def test_real_dataset_two_modes_match(self):
        """内置 UPS 数据：同配置下完整/剪枝验证的早停轮、最佳轮、权重一致。

        串行（在途上限 mock 为 1）下判定必然先于下一轮验证，截断位置确定，
        可稳定断言真实数据上确实发生截断；并发下截断位置受调度影响，
        但等价性（刷新轮永不被截断）不受影响，由其余并发用例覆盖。
        """
        common = dict(max_epochs=20, val_delay=0.0, jitter=False, lr=3.0)
        full = make_session(**common, val_mode=engine.FULL)
        # 8 段时大学习率反弹轮可在验完整集前触发截断
        pruned = make_session(**common, val_mode=engine.PRUNED, val_segments=8)
        # 对照：不同分段数（含可能零截断）下等价性仍须成立
        coarse = make_session(**common, val_mode=engine.PRUNED, val_segments=5)
        with mock.patch.object(engine, "MAX_IN_FLIGHT", 1):
            async_run(engine.run_session(full))
            async_run(engine.run_session(pruned))
        async_run(engine.run_session(coarse))

        for s in (pruned, coarse):
            self.assertEqual(s.status, full.status)
            self.assertEqual(s.best_epoch, full.best_epoch)
            self.assertAlmostEqual(s.best_val_loss, full.best_val_loss)
            np.testing.assert_array_equal(s.best_weights, full.best_weights)
            full_judged = [r.epoch for r in full.records if r.state == engine.JUDGED]
            s_judged = [r.epoch for r in s.records if r.state == engine.JUDGED]
            self.assertEqual(s_judged, full_judged)
            for r in s.records:
                if r.state == engine.JUDGED:
                    self.assertEqual(r.total_val_count, s.dataset.n_val)
                    self.assertGreaterEqual(r.validated_count, 1)
                    self.assertLessEqual(r.validated_count, r.total_val_count)
        self.assertGreaterEqual(pruned.n_pruned, 1)
        # 截断轮的已验样本严格少于整集，且与说明/标记一致
        for r in pruned.records:
            if r.pruned and r.state == engine.JUDGED:
                self.assertLess(r.validated_count, r.total_val_count)
                self.assertIsNone(r.val_loss)

    def test_pruned_snapshot_fields(self):
        """快照暴露验证方式、已验样本数与截断标记。"""
        session = make_session(max_epochs=8, val_mode=engine.PRUNED,
                               val_segments=6, lr=3.0)
        async_run(engine.run_session(session))
        snap = session.snapshot()
        self.assertEqual(snap["val_mode"], engine.PRUNED)
        self.assertEqual(snap["val_segments"], 6)
        self.assertIn("n_pruned", snap)
        for ep in snap["epochs"]:
            self.assertIn("validated_count", ep)
            self.assertIn("total_val_count", ep)
            self.assertIn("pruned", ep)
            if ep["state"] == engine.JUDGED:
                self.assertGreater(ep["total_val_count"], 0)
                self.assertEqual(ep["pruned"], ep["validated_count"] < ep["total_val_count"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
