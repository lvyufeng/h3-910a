# ConvRot INT8 on 8×910A — 产物索引与续作说明

本目录是 #30「910A 单卡整片部署 vs 4090」的全部离线交付物。**没有真机实测数据**：
所有 `*_20261208.json` 都是离线回执，字段 `not_claimable`/`open_items` 明确列出各模块不承诺的东西。
真机执行计划见 [docs/h3-910a-deploy-runbook.md](../../../../docs/h3-910a-deploy-runbook.md)。

## 1. 契约（Conformance）

| 文件 | 作用 |
| --- | --- |
| `ck_activation_contract.py` | ConvRot 激活契约：float→I8 + 行 scale（CK 语义） |
| `ck_epilogue_contract.py` | 尾声：`(f32(acc)·x_scale)·w_scale + outdtype(bias)` |
| `ck_projection_model.py` | 合龙模型：float→I8→I32→尾声，五站摘要 |
| `qkv_i8_slab.py` / `qkv_i8_fixture.py` | 已验证的 B05 固定形状（M=16,K=5376,N=21504）发射器与夹具 |
| `quant_oracle.py` / `real_qkv_inputs.py` / `real_qkv.py` | 量化 oracle 与真实 block-0 QKV 输入/参考 |

## 2. 容量、时间几何与判据

| 文件 | 作用 |
| --- | --- |
| `capacity_model.py` | 流式字节、所需 TOPS、重叠/持平条件 |
| `token_geometry.py` | 从 SGLang v0.5.23 源码推导：800×448×107 → **11,378 token** |
| `roofline_floor.py` | 片时地板与 1.29× 效率判据 |
| `production_kernel_plan.py` | 四类投影形状（真实文件确认）与 M-tile 方案 |
| `production_l1_plan.py` | K 分段后的 L1 字节（≤ 已验证 430,080 B） |
| `hbm_budget.py` | 整张 DiT 常驻可行性（910A 32 GB：余量 6.64 GB；4090 24 GB 放不下） |
| `lane_phases.py` | 每 clip 阶段流量（含 66.71 GB 文本编码器），两配方对比 |

## 3. 生产核（源码就绪，未编译）

| 文件 | 作用 |
| --- | --- |
| `production_i8_core.py` | 参数化发射器（B05 图语义保持，未编译） |
| `production_i8_chunked.py` | K 分段发射器（跨段累加，未编译） |
| `production_packer.py` | 主机侧打包/反打包（与 B05 逐字节等价） |
| `projection_reference.py` | 整数算术 oracle：打包→分块→int32→反打包→尾声 |
| `weight_layout.py` | 真实文件头解析：50 block 布局与 offload 精确字节 |
| `production_bench_plan.py` | 四形状 × M=256 的设备会话计划 |
| `production_bench_run.py` | 基准编排（失败即关闭）；设备侧只剩 `AscendBackend` |

## 4. 执行器与验收

| 文件 | 状态 |
| --- | --- |
| `run_ckquant.py` + `runtime/run_convrot_ckquant.sh` + `summarize_ckquant.py` | **C02 就绪**，等授权 |
| `run_i8_micro.py` / `run_qkv_slab.py` / `run_real_qkv.py` | C01 已验证的传输/构建/注册基础 |
| `ts58_host_audit.py` | 主机侧审计（pin/station/ABI 投影） |
| `paired_acceptance.py` | 8 对 8 验收计分器（全部硬门，fail-closed） |

## 5. 证据

- `ts133_baseline_20261207.json`：4090 参考（8 卡、SGLang 0.5.23、DiT SHA、组份字节）
- `ts58_*.json`：910A 侧历史回执（B05 通过、C01 通过、若干 refused/attempt）
- `*_20261208.json`：本会话全部离线回执（含哈希与 not_claimable）

## 6. 续作：缺什么

主交付的下一步必须真机执行，且**只差用户授权**：

1. **C02 五站摘要**：在 #30 评论 `h3-910a:convrot:ckquant20261208c02:execute-once`，租 ts-58，跑
   `chat`/runbook 第 3 节；判据 G1。
2. **C03 生产形状持续 INT8**：目标机落盘 `AscendBackend`（prepare/launch/readback_slice/close），
   用 `production_bench_plan` + `production_bench_run` 跑四形状；判据 G2（≥146.15 TOPS 或如实报告）。
3. **C04 K 分段数值验证**：设备输出与 `projection_reference` 逐位相等；判据 G3。
4. **P4 单卡整片**（两种配方）→ **P5 2/4/8 路** → **P6 8 对 8 配对验收**（`paired_acceptance.py`）。

边界不变：不中继权重、不在 devbox 编译、不动原生 TP 基线/共享 SDK/精度门、只用明确授权且租约有效的资源。
