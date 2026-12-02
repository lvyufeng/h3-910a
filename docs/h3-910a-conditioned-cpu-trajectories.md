# HyperFlow 与 Pika FL2VA：有条件采样的 CPU 回归

[部署主任务 #21](https://github.com/lvyufeng/h3-910a/issues/21) · [八项部署矩阵](h3-910a-variant-deployments.md) · [R324 及历史实机回执](h3-910a-variant-r324.md) · 2026-12-02（北京时间）

从 `4d0da30` 续接。**Keep 两条独立 CPU 回归；真机接入仍待验证，不放行精度或部署。** 本轮无设备作业或租约、真实权重读写或搬运、编码器／VAE 运行或媒体生成；不改私有 worker、已部署原生 H3 或 FastH3 Omni。累计仍是 **4/8 真 910A 有声结构冒烟，0/8 完整生产验收**。历史四条实际为 864×480／124 帧，不是 deploy-check 的 832×480 门。

## HyperFlow：双时钟六步 Euler，η=0

- [#23 登记](https://github.com/lvyufeng/h3-910a/issues/23#issuecomment-7342223571)：保留 `VideoRebirthAI/hyperflow-h3-flash@6834923e1a9ca4d15a2349a622b6677bea1404cb` 的 `fl2va_bf16` 身份。按[原发布 blocks](https://github.com/Video-Rebirth/hyperflow-h3-flash/blob/dc67ea77de7795a570a41f98dc97e48f66a5828b/src/hyperflow_h3_flash/blocks.py)和[公开 Diffusers v0.40.0 scheduler](https://github.com/huggingface/diffusers/blob/d035dcd7cc7c88e0a154609b62887d50bba9fdc2/src/diffusers/schedulers/scheduling_minimax_h3.py#L223-L283)保留已 shift 的两张 12/3 sigma 表、用 scheduler 的 FP32 `t`、从下个 sigma 得到 `r`。发布者只替换设表和 denoiser，不换[官方 scheduler 更新块](https://github.com/huggingface/diffusers/blob/d035dcd7cc7c88e0a154609b62887d50bba9fdc2/src/diffusers/modular_pipelines/minimax_h3/denoise.py#L220-L237)。[源码清单](../artifacts/deploy/variants/hyperflow/upstream_sampler/PROVENANCE.json)留存四份逐 Git blob 和 SHA-256 核验的 Apache-2.0 文件与许可／归属。
- [CPU 轨迹](../artifacts/deploy/variants/hyperflow/hyperflow_cpu_trajectory.py#L77)从已经打包的 FP32 音视频行、BF16 prompt、FP64 位置、已加噪 keyframe 前缀开始；六次收到音视频完整 velocity，以两条时钟仅更新目标行，不再抽噪声，原有前缀逐位不变。CPU 诊断预算为最多 32,768 packed 行（含最多 4,096 prompt 行）、64 MiB 输入；拒绝 padding、Ref2VA、非真实 CPU tensor、错误 dtype/布局和非有限目标预测或更新。
- **算术拒绝项：** `x0 = x + (1 - t) * v.float()` 的系数，不能替换成已存 `sigma`；只有 Euler blend 的 ratio 来自 `sigma_next / sigma`。最后一步视频系数是 `0x3e22df68`（`1-t`），已存是 `0x3e22df67`。在同一 FL2VA 合成末步输入，把后者错用于 `x0`，视频 **96/480** 个 FP32 字不同（max abs `5.960464477539063e-8`），音频 **40/128** 个不同（`2.384185791015625e-7`）；余算不变。不是实卡误差或容差。旧纯 Python `sample_dual_time` 是代数示例，不作逐位 oracle。
- [独立回归](../artifacts/deploy/variants/hyperflow/test_hyperflow_cpu_trajectory.py)执行公开设表、denoiser 和更新/scheduler 定义，只 stub 外层 pipeline；有/无 keyframe 两路输入和每步/末态相对源码 **0 字差**。另以初始化的小图核对两头六次 ABI，不用发布权重。首次测试的 oracle 用 `locals()` 误捕获 4 个闭包变量，两个 case 被误判签名不符；改为只收集发布调用签名，再跑全套（未改 oracle 算法或容差）。
- 真实下一门：先在私有设备入口核对 live scheduler 的 `t/r` 和实际 padding／target slice；独立复验 [R321 的 `context_embedder` 首处分歧](h3-910a-variant-r321.md)和 [R323 真 TP2 的 replica 投影／低秩 reduction 差异](h3-910a-variant-r323.md#其他路线的真卡证据与边界)，再验证真实条件（文字和帧）、六步和双 VAE。未把 R324 部分 CPU 权重 forward 或 R321 单卡 128 合成行当整模成功。

## Pika FL2VA：首末帧精度和三路 RNG

- [#24 登记](https://github.com/lvyufeng/h3-910a/issues/24#issuecomment-7342228667)：[发布源码](https://github.com/Pika-Labs/Pika-H3-Flex/tree/f961d7ed09a5932b7533559211b7d233e8f1c8e8)、[布局源](https://github.com/huggingface/diffusers/tree/3a2f35d4efa4c059c8bfb3bc0d6c906264895c81)、基座 `42ed227ee7df40d41602854ae760620d6eb651fe`、FL2VA adapter SHA-256 `8ed6115d647ab11c1b38d04e63c4c6e1594128ae312f7b5635cd50563b7b9327`。不是独立 Ref2VA，也不是已有 FL2VA 基座上的 T2VA 真 910A 样片。
- [CPU 首末帧入口](../artifacts/deploy/variants/pika/pika_fl2va_cpu.py#L84)要求按 `first,last` 输入两张已编码 FP32 `[1,1,24,H,W]` latent 和 BF16 prompt。按 [`bf16_conditioning_v1`](https://github.com/Pika-Labs/Pika-H3-Flex/blob/f961d7ed09a5932b7533559211b7d233e8f1c8e8/src/pika_h3/core/numerics.py)先把媒体转 BF16，再在 [wrapper](https://github.com/Pika-Labs/Pika-H3-Flex/blob/f961d7ed09a5932b7533559211b7d233e8f1c8e8/src/pika_h3/core/wrapper.py#L80-L94)扩回 FP32 执行 `0.999·x + (1-0.999)·ε` 并 pack，不把结果缩回 BF16。固定两帧前缀，采用 FP64 首末帧坐标和 `False` 的条件更新掩码；目标媒体保持 FP32。
- [原评估 RNG](https://github.com/Pika-Labs/Pika-H3-Flex/blob/f961d7ed09a5932b7533559211b7d233e8f1c8e8/src/pika_h3/core/evaluation.py)：`S` 抽视频后音频初值，`S+7919` 连续抽首→末两次 anchor，`S+1` 做 **10 次**目标 re-noise（前五步各视频后音频，最后一步不抽），共 **6 次**合成回调。这不是 HyperFlow 的 Euler。 [独立 Torch/NumPy oracle](../artifacts/deploy/variants/pika/tests/test_pika_fl2va_cpu.py)比较每步布局／掩码／条件行／目标行及末态逐位相同；预测前缀置 NaN 也不消费。纯 FP32 输入混合、混合后再缩 BF16 或为末帧重用首帧噪声都能被该 fixture 区分。
- **拒绝旧空间坐标的逐位等价。** `(F,H,W)=(2,46,254)` 的有界合成探针，旧 `area**0.5` 对照发布 `np.sqrt` 在 **3,048/35,076** 个 FP64 位置字上不同（max abs `1.7763568394002505e-15`）；复现候选差异后，仅新首末帧入口选用 `math.sqrt`，复测该形状的六次布局 **0 字差**。不是对历史服务精度的重新判定。
- **保留旧 ABI，不作发布参考。** [旧 helper](../artifacts/deploy/variants/pika/pika_model_runtime.py#L80)共享 anchor／目标初始流且 blend 后回到输入 dtype；新入口不走旧准备逻辑，只复用 packed generator、采样器和布局代码。只有新入口显式指定 `layout_device="cpu"`；未改既有调用的默认行为或原生 hook。先在有租约的 910A 核实真实首末帧生产者、精确 adapter 命中、FP32 媒体／Half 候选转换门与 6/10 实测；Ref2VA 仍单独走 [FP32 单图](../artifacts/deploy/variants/pika/pika_ref2va_cpu.py)及其真实独立 trunk，不替代本项。

## 回归与恢复条件

| 本地套件（Python 3.12.3、Torch 2.10.0+cpu、NumPy 2.3.5） | 基线通过／跳过 | 本轮通过／跳过 |
| --- | ---: | ---: |
| HyperFlow，新增 6 项 | 253／1 | 259／1（缺 `safetensors`） |
| Pika，新增 7 项首末帧 | 417／13 | 424／13 |
| 通用媒体与部署回执 | 179／0 | 179／0 |

本轮未测真机 cold/warm、rank-max、HBM、设备 kernel、copy 或 collective，不覆盖历史读数。

[#21](https://github.com/lvyufeng/h3-910a/issues/21)、[#23](https://github.com/lvyufeng/h3-910a/issues/23)、[#24](https://github.com/lvyufeng/h3-910a/issues/24) 均保持 open，执行人 `lvyufeng`，核对时无原生 blocked-by 依赖；[Project #10](https://github.com/users/lvyufeng/projects/10) 的凭证仍缺 `read:project`，活字段未读取、未修改。恢复 Project 读写并领取已获准同代 **真 910A** 的 live lease 后再开新实机请求。保持各候选独立，不以编号 910B、其他变体的输出或 CPU 回归充数。
