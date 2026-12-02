# Pika 首末帧与 FastH3 V2 长序列：原生接口的 CPU 验证

[部署主任务 #21](https://github.com/lvyufeng/h3-910a/issues/21) · [八项部署矩阵](h3-910a-variant-deployments.md) · 2026-12-02（北京时间）

从 `04cff53` 续接。**Keep 两条 CPU 诊断和 FastH3 分块预算修正；不放行 910A 数值或服务。** 使用公开 `vllm-omni@8656334235dcd1c034dc61443fbcf6e3c4550ce3` 的已核源码，不运行私有 worker、不加载权重、不编码或生成媒体。累计仍为 **4/8 真 910A 有声结构冒烟，0/8 完整生产验收**。CPU 的 832×480 对应行数不改变历史真机样片的 864×480／124 帧规格。

## FastH3 V2：832×480／124 帧形状，单个合成 attention 块

- [#26 登记](https://github.com/lvyufeng/h3-910a/issues/26#issuecomment-7343439585)：固定 `FastVideo/FastVideo-FastH3-8-Step-V2@3da2ddfe1954d9cda4c05b643dc0f26007a655c5`。8 次模型评估、video/audio shift 10/3、tile64、sparsity 0.8 的发布契约不变。本轮**不运行这 8 次评估**，只执行配对 CPU 实现的一层 attention，输入为 seed 6301 的合成 Half Q/K/V/gate，分别用原值和 NaN 尾部运行。QKV、gate 投影和并行策略是 fixture。只在测试实例绑定了 50 个槽位，实际执行其中 1 个两次；没有运行 50 层、encoder、TP/HCCL 或 VAE。原 `plan_v2_launch`/CUDA provider gate 继续拒绝。
- **基线缺陷与修正。** 旧 planner 按 chunk 局部最大 query 高度收费；实际 gather 用全局最大高度 64，计数又少记了 query padding。固定视频 patch 网格 `(5,5,5)`、`(49,64,30)` prefix、D128×1 的小 CPU fixture：旧实现 4 个 query 矩形与预算不符，实际 **190,208** 个 logit cells、回执 **72,199**；修正后实际与回执都为 **96,544**，旧/新输出 **0/34,304** 个 Half 字不同。按旧算式静态重算本轮长形状：估计报 **63,239,311 B**，旧执行矩形代入同一算式最大 **77,189,978 B**，371 个 chunk 中 **49** 个超过 64 MiB；没有执行旧长形状。新实现用核对过的 `chunk.query_rows_max` 分配，计数包含矩形的 query/key padding；在进入算术前拒绝不一致的 gather 计划。它是候选修正，不替换已部署内核或自动放行精度。
- **新长形状执行。** [独立 opt-in 测试](../artifacts/deploy/variants/fastvideo/tests/test_v2_native_backend_proof.py)用公开 packer、denoise branch 和 attention 方法，49 文本行 + 207×2 音频行 + 14,430 视频行（`[37,15,26]`），**14,893/14,912** 有效／对齐；输入 `[1,14912,7,128]`。7 head 只是 TP8 的单 rank **形状**。8 个 prefix tile、280 个 video tile，每视频 query tile 保留 56 个视频 tile 及全部 prefix；prefix query 按发布规则读取全部有效键，gate 用全部 288 个池化块。每次执行实际覆盖 2,016 个 `(head,query block)`、371 个 gather chunk、361,509,471 个有效选中行对、509,690,965 个含 padding 的 gather logit cells、580,608 个池化 score cells。最大单次 logit 矩形 1,554,048 cells，无全行稠密矩阵。**63,239,311 B 是单 chunk 临时量估计，不是整进程峰值、设备 HBM 或持久张量预算。**
- **独立对照与精度边界。** 公开 tile 几何逐项匹配；NumPy FP64 在抽取的 12 行 × 7 head（56 个不同 head/block，包括 prefix、正常视频和边缘 tile）对照有效键集合，全部一致，抽样 top-k 边界最小分差 `9.662517401454705e-8`。按 CPU Half core／compressed／乘／加顺序，仍差 **12/10,752** 个字，最大绝对差 `1.9073486328125e-6`；对未舍入 FP64 最大差 `7.535319101519e-6`。用无 gate、仅已选池的 gate 两种反例比较，分别差 10,676、6,252 字。将四路末尾 **19 行**全部改 NaN，两个完整输出 **逐位相同**，恢复的输出后缀为正零；本地输出摘要 SHA-256 `32547613d8cacd74b092737d9b281189044eb2bfab7c3eed574b17154ab9e616`。这是同样合成 CPU 输入的验证，不是 CUDA kernel、真实 gate 权重、BF16→FP16 转换或 910A 的逐位等价。历史 [R323 真 910A 小形状两路径 73,479 个 Half 字差](h3-910a-variant-r323.md#其他路线的真卡证据与边界)仍未接受。

## Pika FL2VA：公开 Omni 的首末帧分支

- [#24 登记](https://github.com/lvyufeng/h3-910a/issues/24#issuecomment-7343436138)：原 Pika `f961d7ed09a5932b7533559211b7d233e8f1c8e8`、base `42ed227ee7df40d41602854ae760620d6eb651fe`、FL2VA adapter SHA-256 `8ed6115d647ab11c1b38d04e63c4c6e1594128ae312f7b5635cd50563b7b9327`（本轮未加载）。[CPU 接线](../artifacts/deploy/variants/pika/pika_fl2va_native_cpu.py#L184-L284)复用已编码首末帧的 BF16 预转换→FP32 混合与三路 RNG，检查公开 Omni packer、branch、layout types 三份完整源码 SHA-256，执行选定定义，不导入 Omni 服务或真实模型。仍使用未改的 `native_pika_denoise`，保持 `S` 视频→音频两次初值、`S+7919` 首→末两次 anchor、`S+1` 十次目标重加噪。
- [九项新增回归](../artifacts/deploy/variants/pika/tests/test_pika_fl2va_native_cpu.py)逐位验证同一 fixture 的六次 FP32 scatter／gather、有效行 FP64 位置、实际 `fill_timesteps` 与 unique/inverse 两路时钟、视觉 tag 文本行/音频行、固定首末帧和末态 latent。主 fixture 有效 126 行、对齐 128 或显式 192 行；另验 `(F,H,W)=(2,46,254)` 的 11,692 有效／11,712 对齐行。原生 pad 为 tag `-1`、零坐标和零 scatter，时间沿用视频目标；要求 `[0, used, physical]`。错误前缀 mask、错序、错分区、源漂移或非 CPU 输入拒绝，**不**启用旧 unpadded plan 或 Ref2VA。
- **拒绝直接复用 Omni 的默认加噪。** 公开 [condition_noise.py](https://github.com/vllm-project/vllm-omni/blob/8656334235dcd1c034dc61443fbcf6e3c4550ce3/vllm_omni/diffusion/models/minimax_h3/condition_noise.py#L46-L89) 的 unguided 视觉路径对每个 anchor 重置同一 seed，从更长的 channel-first 张量切取；不是 Pika 的连续外部形状 draws。保留现有 native 对完整 velocity 的有限性检查：条件预测 NaN 时第 0 步拒绝，发布语义 CPU 路径则先丢条件预测并完成 6/10；成功的逐位比较限于已测的有限 velocity cases。实际私有首末帧 producer、有效精度、真 LoRA 命中及两路 VAE 尚未测，不改 native T2VA 服务或 Ref2VA 拒绝门。

## 回归、恢复门

| CPU 套件（Python 3.12.3 / Torch 2.10.0+cpu / NumPy 2.3.5） | 基线通过／跳过 | 本轮通过／跳过 |
| --- | ---: | ---: |
| FastH3 默认 | 307／2 | 310／3（含 1 项长形状 opt-in） |
| FastH3 单独运行长形状 | 未执行 | 1／0（两次 attention，用于后缀 A/B） |
| Pika 全套 | 424／13 | 433／13 |
| 通用媒体与部署回执 | 179／0 | 179／0 |

没有真机 cold/warm、rank-max、设备 HBM、kernel/copy/collective 或质量新测量；不用 CPU 测试用时当产品数据。检查时 [#21](https://github.com/lvyufeng/h3-910a/issues/21)、[#24](https://github.com/lvyufeng/h3-910a/issues/24)、[#26](https://github.com/lvyufeng/h3-910a/issues/26) 持续 open、执行人 `lvyufeng`、GitHub native blocked-by 为空。Project #10 凭证缺 `read:project`；活字段未读未写。两台历史 910A `ts-58/88` 的实时只读探针返回 SSH `Permission denied (publickey,password)`（工具列在 dormant 池），`owned` 中只有 4090 空闲，`ts-217` 仍有 15 个 compute processes。没有领取/变更租约。先恢复 Project 访问、同代主机 SSH/资源授权和有效租约；再执行 Larry 隔离复验、Pika 首末帧与独立 Ref2VA 的真实 producer 验证、V2 私有初始化与真实 D128 长形状严格比较。不以 CPU、其他模型的输出或编号 910B 填部署证据。
