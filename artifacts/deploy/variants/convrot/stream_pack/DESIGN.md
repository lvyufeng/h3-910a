# stream_pack：ConvRot 流式权重打包/搬运优化设计（只读分析，未实测新数字）

数据来源：仓库内既有 C141/C142/C153 receipt 与源码；C142 为启用 C118 主机缓存的 50 步成片基线（整片 7,983.251 s，walk 合计 7,022.325 s）。本文所有“预计/估算”均非新实测。

## 1. 每步成本拆解（C142 实测，50 步）

| 段 | 字节/步 | 实测 | 说明 |
|---|---|---|---|
| 40 块槽载荷 H2D | 15,494,369,280 B（40×387,359,232） | `h2d_submit_sync_s` 合计 51.501 s，均值 1.030 s/步（1.013–1.053） | 有效 ~15.0 GB/s |
| 临时可写拷贝 | 15,414,067,200 B（40×I8，缓存只覆盖 I8） | `temp_copy_and_h2d_sync_s` − H2D ≈ 9.49 s/步，50 步合计 ≈474.5 s | `bytearray(ent.payload)`，有效 ~1.62 GB/s |
| 临时拷贝+H2D 合计 | — | 525.998 s，均值 10.52 s/步（8.84–10.627） | 缓存 receipt 实测 |
| host layout read/pack | 非 I8 仅 80,302,080 B/步 | C142：2.414 s 合计，0.048 s/步；C141/C153 无缓存：30.8–31.5 s/步 | 打包对象为 I8（`pack_static_weight`） |
| 槽分配/bookkeeping | 0（槽在 initialize 一次性分配） | 未单独计时，估 <0.1 s/步 | `_fill` 内 `_budget()`/`_identity()`；`_allocate` 只在启动 |
| 其余（50 层计算等） | — | 中位步 135.95 s；均值 140.45，min 123.45，max 375.72（step0 含 cold prime 66.79 s） | backbone 合计 6,869.18 s |

逐块几何：`FILE_BLOCK_BYTES=387,359,520`；`DEVICE_SLOT_BYTES=387,359,232`（去掉 4×72 marker）；I8 权重 385,351,680 B/块（占槽 99.48%）；非 I8（4×F32 scale + aux）2,007,552 B/块。整片 H2D 共 774,718,464,000 B（50×15.49 GB）。

## 2. 根因

1. **数据每步完全相同**：同一 checkpoint、同一 50 块；10 块常驻，40 块每步经唯一瞬态槽重填。`_TenPlusOne.take` 中 `contents[slot]!=index`，slot 10 在 10..49 间轮转必然 miss；C142 `fills=[1]*10+[50]*40`、每步 `h2d_bytes` 恒为 15,494,369,280。C118 的 7840 hits/160 misses、`bypass_fills=0` 也证明 40 块 I8 源区间跨步字节恒定。
2. **不能重叠**：单瞬态槽被当前层 `_Borrow` 占用；`_fill` 在 `layer()` yield 之前同步执行，每张量 `copy_(non_blocking=False)` + `synchronize()`；`layer()` 首尾再 `synchronize()`；`_FencedBridge.fa910a_launch` 每次 launch 前做全局 `torch.npu.synchronize()`。无第二槽、无独立 stream/event，预取会覆盖在算层。
3. **C118 已省/未省**：已省 I8 的跨步读+打包（30.8→0.05 s/步，cold prime 66.79 s 一次性）；未省（a）因 `torch.frombuffer` 要求可写缓冲而每步 `bytearray(bytes)` 全量拷贝 15.41 GB ≈9.49 s，（b）同步 H2D 15.49 GB ≈1.03 s，（c）非 I8 每步 80 MB 读 0.048 s，（d）以上全部串行。

## 3. 方案排序（估）

| 序 | 方案 | 改数值? | 预期收益（估算） | 备注 |
|---|---|---|---|---|
| 1 | 消除临时拷贝：缓存条目改为构建后只读的私有可写 buffer（如 sealed memfd + `MAP_PRIVATE` 写视图，或进程内只读 `bytearray`）直接喂 `_put`，保留 source/packed sha256 校验 | 不改 | ≈9.5 s/步，≈474 s/片（~6%） | 最小改动、最大确定性；需防误写 |
| 2 | 异步 H2D + 第二瞬态槽（双缓冲）：+387,359,232 B，改 `_TenPlusOne` 与 `_put`/launch 的 fence 为 event/stream | 不改（前提：fence 严谨、字节一致） | 上限 10.52 s/步，≈526 s/片（~6.6%）；现实 3–7 s/步 | 需拆全局 synchronize；改变 10+1 不变量与断言 |
| 3 | 跨步常驻更多 device 块（甚至 40 块全常驻）：估算峰值 9.0+15.1≈24.1 GB（32 GB 内） | 不改（但结构性改 store） | 消除 10.52 s/步，≈526 s/片 | 改动最大，受 LIMIT/RESERVE/不变量/审批制约 |
| 4 | 预取下一层与计算重叠 | 不改 | 同方案 2（是其应用层） | 单槽不可行 |
| 5 | 只搬 INT8、非 I8 常驻 | 可能改 | 非 I8 仅 80.3 MB/步（0.52%），<0.05 s/步 | 收益可忽略，不建议 |

## 4. 风险与阻塞

- **设备内存**：C142 峰值 reserved 8,990,490,624 B（8.99 GB）、allocated 7,454,553,088 B（7.45 GB），32 GB 卡余量足；加 1 槽仅 +0.39 GB。但必须过 `_memory` 的 `p.ref.LIMIT`/`RESERVE`/workspace 核算，不能假设 32 GB。40 块全常驻约 24 GB，须实测并通过审批。
- **主机缓存上限**：`CACHE_KW`：`worker_cache_bytes=15,414,067,200`（40×BLOCK_PAYLOAD）、`cohort_budget_bytes=16<<30`、`worker_count=1`、`host_reserve_bytes=32<<30`；C142 `minimum_available_bytes=717,910,724,608`，余量充足。无拷贝方案不增加缓存字节。
- **不变量**：「10 常驻+1 瞬态」写死在 `_TenPlusOne`、`store._slots`（11 槽）、`fills` 断言、`slot_payload_bytes*40==H2D`、`h2d_bytes==steps*15,494,369,280`。改结构必须同步更新这些断言及 C141/C142 receipt 校验。
- **checkpoint 身份**：`_Store._stamp`/`_identity()` 绑 fd 的 inode/size/mtime；`_source_identity` 还校验 `WEIGHTS_PATH` resolve 与 `full_sha256`/`header_sha256`；缓存 key 含 `(FULL_SHA, HEADER_SHA, stamp, LAYOUT, layer, name, span)`，并比对 `source_sha256`/`packed_sha256`。缓存必须保持进程私有、不可跨进程/禁止 fork；任何绕过都可能喂错权重。

## 5. 单卡验证计划

1. **离线**：先跑现有 `test_layer_staging.py` / `test_immutable_pack_cache.py` / `test_host_pack_cache.py` 单测，验证状态机/身份校验。
2. **单卡短探针**（4 步，复用 C141/C142 lean 路径，独立命名租约）：
   - (a) 字节一致：`verify_upload=True` 对每次 H2D 做设备 digest（`_verify_transfer`）；核对 `full_sha256`、`registrations==4`、`marker_count==200`、`fills`、每步 `h2d_bytes==15,494,369,280`、`layout_read_pack_s`、`h2d_submit_sync_s`；缓存 `entries_sha256==CACHE_ENTRY_ROLLUP`、`source_sha256`/`packed_sha256` 逐项同 C142；walk/terminal/clip 用 `_compare_walk`、`_compare_transition` 对 C142 校验。
   - (b) 计时：逐步记录 `wall_lean_s`、`temporary_copy`、`h2d_submit_sync_s`、`layout_read_pack_s`，与 C142 均值 140.45/中位 135.95/临时+H2D 10.52 s 步对比；4 步看方向，确认后再 50 步。
   - (c) 不抢卡：只走既有 checked single-card runtime（`_runtime_guard` + `authorize` 命名租约），先确认无运行中租约/任务再申请，串行；不 ssh、不下载权重、不并跑。

## 6. 收益区间（相对 C142：整片 7,983 s，中位步 135.95 s；均为估算）

- **乐观**：无拷贝 + 异步双缓冲全部隐藏 → 省 10.52 s/步，步 ≈125.4 s，片 ≈7,457 s（省 ≈526 s，≈6.6%）。
- **现实**：无拷贝落地（≈9.5 s/步），H2D 异步部分隐藏 → 省 9.5–10.5 s/步，片 ≈7,510–7,460 s（省 ≈475–525 s，≈6.0–6.6%）。
- **悲观**：仅部分消除拷贝或受主机内存带宽/同步约束 → 省 3–5 s/步，片 ≈7,730–7,830 s（省 ≈150–250 s，≈1.9–3.1%）。
- 方案 3（更多常驻）若获批，上限同乐观档（≈526 s），但落地与审批风险最高。
