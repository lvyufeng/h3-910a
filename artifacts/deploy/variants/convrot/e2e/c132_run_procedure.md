# C132 · 未来获准 ts-133 单 worker 观测的执行程序（仅文档，不构成许可）

本文件只描述**将来**在获准机器上如何跑一次 C130+C131 观测。它不申请租约、不授权启动、不下载权重、
不改现网/TP/共享 SDK，也不产生任何性能数字。缺任何一项前置即停止，不得用替代机或合成结果顶替。

## 1. 适用条件（全部满足才可开始）

- 实时 `ts_scan(max_age=0)` 判定该 4090 为 `FREE`，并已用 `ts_claim` 取得**命名**租约
  （`ci_days=3, reclaim_days=7`，`allow_ci=false`；未获授权的 dormant/CI 一律不碰）。
- 独立隔离的物理单卡、单 worker、单请求；无其他活动 worker 或计算进程；无 PDD/LoRA/缓存/图重放/降步。
- 已核验的 DiT `e889202c41dafb67b10d67b97f0d8541508036a6090af23425a5c2615d03c47a`，
  以及两份互相独立的安装/执行回执摘要（`install_sha256 != execution_sha256`）。
- 原始首末帧 PNG 字节（`b9c48c56…` / `7cbd7719…`）与提示词取自**实际分发**，
  请求身份必须是 C112 `868ff31c…` 与 C98 `42e19ca9…`；本地重新生成的 PNG 不算。
- 仓库侧未改：`c125_reference.py`、`c125_observer.py`、C124 的 93 项清单；
  `python3 -B -S -m unittest artifacts.deploy.variants.convrot.e2e.test_c130_observer` 全通过。

## 2. 入口写法

必须包住 **GPUWorker 的单请求分支**，不能直接包 stage（否则观测会以 `expected +worker` 失败关闭）：

```python
from artifacts.deploy.variants.convrot.e2e import c130_observer as obs

with obs.observe_one_request(torch=torch, batch=req, authorized=auth,
                             observed_inputs=observed_inputs, asset_sha256=DIT_SHA,
                             install_sha256=INSTALL_SHA, execution_sha256=EXEC_SHA,
                             witness=True) as receipt:
    worker.execute_forward([req])          # len==1，return_req/defer_finalize 均为 False
```

- `req` 必须是上面那个对象本身；`observed_inputs(req)` 每次都要从实际分发读原始字节，
  `auth()` 每次调用都要重新核验身份、租约与期限。
- 这是**非计时**的正确性运行：不得计时、不得评分，也不得与 `one_lane_acceptance.py` 的计时口径混用。

## 3. 结束后必须核对

- 回执 `schema == 'h3.c130.untimed_sgl_observation/v1'`，且 `c98_trace` 通过 `ref.reconcile`
  （sigma 表必须与 C123 原生表逐字一致，否则直接拒绝）。
- `worker_binding`（requests=1、return_req/defer_finalize False、internal_prewarm False、grouped False）。
- `update_scalars_sha256` 与 `adapter_routes_by_step`；`input_witnesses` 22 个键齐全。
- 任何异常、缺项或 profiler 被顶替都意味着**没有回执**，不得当作部分成功。
- 与 910A 侧比较时的两处口径：BF16 一律按有符号 int16 字；`packed_tags_clamped_sha256` 的 pad 行是 0，
  而 C104 用 −1，比较前须把末 `pad_rows` 行置 −1，或两侧都用 clamp 口径重算。

## 4. 清理

私有进程与 IPC 清零、`ts_release` 后 `ts_leases` 回读为 0，并把清理结果写进 #30。
未取得回执的尝试同样要清理并如实记录。

## 5. 仍然不做的

不申请 CI、不用换机合成替代、不外推整片时延；端到端合格片/小时与 P95 仍须两侧各 ≥40 片
合格有声片后由 `one_lane_acceptance.py` 判定。
