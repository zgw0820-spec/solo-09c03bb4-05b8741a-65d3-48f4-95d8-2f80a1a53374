# UPS 过热预警模型训练页

基于 **FastAPI + NumPy** 的逻辑回归训练演示：在合成的 UPS（不间断电源）内置样本上
做全批量梯度下降，网页可配置训练轮数上限与每轮验证延迟，实时查看训练/验证进度，
并完整演示**异步乱序验证、按轮号判定、连续两轮未刷新即早停**的过程。
验证支持两种方式：**完整验证**（每轮算完整个验证集）与**分段剪枝验证**
（把验证集拆成多段，已算样本足以证明整集平均损失无法刷新已判定最低值时跳过余下样本）。

## 功能与规则对照

| 需求 | 实现位置 |
| --- | --- |
| FastAPI + NumPy 训练逻辑回归 | `app/model.py`（sigmoid / BCE / 全批量梯度下降，纯 NumPy） |
| 内置样本，且能演示早停 | `app/model.py` 生成 420 条样本；训练集注入 22% 误标注，验证集保持干净，验证损失前几轮见底后反弹 |
| 网页设置训练轮数上限、各轮验证延迟 | `web/index.html` 表单 → `POST /api/train`（`max_epochs`、`val_delay`，另有抖动开关/学习率） |
| 查看训练与验证进度 | 前端每 400ms 轮询 `GET /api/sessions/{id}`，表格展示每轮状态、训练/验证损失与说明 |
| 每轮用当时权重**异步**计算验证损失 | `app/engine.py::epoch_task`，验证协程带延迟、在线程池算 BCE |
| 验证结果可乱序返回，早停按轮号判定 | 延迟加随机抖动；结果先到先标记 `returned`，`judge` 严格按 1..N 顺序判定 |
| 已开始训练但未判定的轮次最多 3 个，有空位才接着跑 | 信号量在发起前 acquire、**判定后才 release**，计数即“已发起未判定”窗口，结构性 ≤ 3 |
| 连续两轮未刷新最低损失即停止发起新一轮 | `PATIENCE = 2`，触发后 `stop_event` 置位，生产者不再创建任务 |
| 忽略触发轮之后的结果 | 触发轮本身有效判定；之后在途结果标 `ignored`，未发起的标 `cancelled` |
| 下载判定范围内损失最低轮的权重，并列取最早轮 | `GET /api/sessions/{id}/weights` 下载 `.npz`；`best_loss` 用严格小于比较，首次达到即保留 |
| 验证方式可选完整/剪枝 | `POST /api/train` 的 `val_mode`（`full`/`pruned`）与 `val_segments`（分段数，默认 5） |
| 分段剪枝：下界证明不能刷新即跳过余下样本 | `app/engine.py::run_pruned_validation`，逐段算逐样本 BCE；下界 = 已验损失和 / 验证集总数 |
| 截断阈值只取“已判定”最低值 | 阈值存于会话 `_judged_best`，仅 judge 判定后更新；已 `returned` 未判定的损失不参与截断，judge 途中刷新则下一段用新值 |
| 截断轮不产生整集损失、只计一次未刷新 | 截断轮 `val_loss=null`、状态 `pruned` 待判定，judge 判定时计一次 stale，绝不把部分均值当整集结果 |
| 两种验证方式结论一致 | 未截断轮的整集损失由同一条逐样本 BCE 路径聚合，与完整验证逐位一致，故早停轮/最佳轮/下载权重相同 |
| 页面显示各轮已验样本数与是否截断 | 快照逐轮返回 `validated_count` / `total_val_count` / `pruned`，会话级返回 `n_pruned` |
| Docker Compose 启动 | `docker compose up --build`，映射 8000 端口 |

轮次状态机：`pending → training → validating → returned → judged`；
剪枝分支为 `validating → pruned（截断待判定）→ judged`；
早停分支为 `ignored`（已发起，结果忽略）或 `cancelled`（未发起）。

### 剪枝验证的判定原理

逐样本二元交叉熵恒非负。设验证集共 n 个样本，已验 m 个的损失和为 S_m，则整集平均
损失的理论下界为 S_m / n（剩余样本按 0 计）。每算完一段：

- 若下界 ≥ 已判定轮次的历史最低损失，则整集均值不可能**严格**刷新最低值，立即截断，
  跳过剩余段；该轮无整集损失，判定时计一次“未刷新”，不能成为最佳轮；
- 否则继续下一段；全部段算完则按完整均值参与判定（与完整验证同数值）。

阈值只来自 judge 已判定的最低损失（首判前为 +inf，不截断），因此验证协程之间即使
乱序返回，先返回但未按轮号判定的低损失也不会错误地截断其它轮次。

## 快速开始（Docker Compose）

```bash
docker compose up --build
# 浏览器打开 http://localhost:8000
```

停止：`docker compose down`。

## 本地直接运行（无 Docker 时）

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

## 接口一览

| 方法 | 路径 | 说明 |
| --- | --- | --- |
| GET | `/` | 训练页 |
| GET | `/api/dataset` | 内置样本概况（特征、样本量、误标注数） |
| POST | `/api/train` | 发起训练，body：`max_epochs`、`val_delay`、`jitter`、`lr`、`seed`、`val_mode`（`full`/`pruned`）、`val_segments` |
| GET | `/api/sessions/{id}` | 查询会话与逐轮进度（含每轮 `validated_count`/`pruned`、会话级 `n_pruned`） |
| GET | `/api/sessions/{id}/weights` | 训练结束后下载最佳轮权重（`.npz`） |

同一时间只允许一个运行中的会话，重复发起返回 `409`；训练未结束时下载权重也返回 `409`；
非法 `val_mode` 返回 `422`。

权重文件内容（`numpy.savez`）：

- `weights`：6 个特征权重 + 1 个偏置，形状 `(7,)`
- `feature_names`：权重对应名称（末位为“偏置”）
- `best_epoch` / `best_val_loss` / `best_accuracy`：最佳轮信息
- `status` / `stop_reason`：结束状态（`early_stopped` / `completed`）与原因
- `val_mode` / `val_segments` / `n_pruned`：验证方式、分段数与有效截断轮数

## 测试

```bash
python -m unittest discover -s tests -v
```

- `tests/test_engine.py`：乱序返回但按序判定、并发窗口结构性 ≤3、脚本化早停、
  并列取最早轮、跑满完成、内置样本真实早停、30 组随机配置模糊测试；
  剪枝专项含下界数学、截断语义（无整集损失/计一次未刷新）、阈值只取已判定最低、
  脚本化与真实数据下两种验证方式的等价性（早停轮/最佳轮/权重）
- `tests/test_api.py`：真实 uvicorn 线程上端到端验证（含乱序轮询、409、权重下载校验、
  两种验证方式结论与权重一致、非法 `val_mode` 返回 422）

## 目录结构

```
app/
  model.py    # 样本生成、逻辑回归、损失函数
  engine.py   # 异步训练引擎（并发控制/乱序/判定/早停）
  main.py     # FastAPI 路由
web/
  index.html  # 训练页（原生 HTML/JS，无构建步骤）
tests/        # unittest 测试
Dockerfile
docker-compose.yml
```
