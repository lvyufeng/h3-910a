# Larry 六步与 Pika 单图：CPU 接口验证与真 910A 复验门

[部署主任务 #21](https://github.com/lvyufeng/h3-910a/issues/21) · [八项部署矩阵](h3-910a-variant-deployments.md) · 2026-12-02（北京时间）

从 `f5ceef6` 续接。本轮未启 NPU 作业、未加载权重、未生成媒体；现网原 H3、FastH3 Omni 和原有数值门不变。累计 **4/8 真 910A 有声结构冒烟、0/8 完整生产验收**，没有新增真机样片。

## Larry v4-600 EMA #28：真实分支源码，合成 logits

[实验登记](https://github.com/lvyufeng/h3-910a/issues/28#issuecomment-7344997163)固定 `larryvrh/MiniMax-H3-Turbo-Lora@43a74557ac3f6539db8e0f2a959d03feb7a81480` EMA `5f3a626cd72c93a8b9318d6760c510bc5092d2ab13aaba1f932c5bab07a416d3`，历史 FL2VA 制品清单 `27505a455257e52ba4d56757ab849e8480a4f21b1cfeaa1ffae4035ed6859eb9`。两者均未加载。真机旧失败 ID 及清理见 [R324](h3-910a-variant-r324.md#2026-12-02-恢复larry-packed-写入修复只做本地验证)：159.334 s、0 次成功 NFE 回执、无 MP4；不重投旧 ID。

- **Keep 已有 packed 写入修复的 CPU 验证。** [专项回归](../artifacts/deploy/variants/community/test_larry_packed_cpu_handoff.py)把已归档的 [branch 基线](../artifacts/diagnostics/round111/source/denoise_loop.py)和[精确 diff](../artifacts/deploy/fasth3/pdd_port.patch)在内存重建，输出全文件 SHA-256 `9009d843a5097f2193d3b1aeb36a679e7ec51d88e655d791738a576a910cd0ea`，与 R324 私有 branch pin 一致。执行选定的 branch 初始化、`forward_kwargs`/`fill_timesteps`，不运行 PDD 或原生 Euler，也不伪造真实模型挂载。用 Omni `8656334` 的公开 packer 和 layout types（不是在新机器上读私有 packer）。原 Half 直接写 FP32，视频、音频分别复现 Torch 的 indexed-write dtype 拒绝；已有修复仅在写入时扩宽，初始与采样状态仍为 Half。两路 seed 324/325 分别按外部形状抽一次，不重加噪；text 和 padding 用视频时钟，音频用独立时钟。保留音频 slope 乘后再除的舍入顺序。
- **实际运行六步 CPU，不等同 6 次真 DiT。** 独立运行发布 [Larry `generate.py`](../artifacts/deploy/variants/community/sources/larry_generate.py)的梯子、双钟、cast/sign/slope 返回表达式及更新循环。小形状 video `[1,24,7,4,6]`、audio `[2,32,3]`，分别在 FP16、BF16 自己的精度内逐位相同，并非两精度互相相同。历史 **864×480／124 帧**对应形状另测 FP16，49 个合成文本行 + 414 音频行 + 14,985 视频行 = **15,448 有效／15,488 对齐行**。每次写入的 FP32 packed 张量与独立对照逐位同，归档拆包得到 `[1,24,37,30,54]`、`[2,32,207]`，末态 **0／1,451,808 个 Half 字不同**。合成视频末态 SHA `1a337b570cfb3662790c433110d47aa89a8fb2966dcfcdd3dbf9e0c8f41007b0`；合成音频 `a75f51168510de5c4a52371fc6281582dd91de7cbf9bab863419bdb9fbe63946`。不证明 CUDA/NPU RNG 相同或任何 910A tensor-parallel 结果。
- **Awaiting approval / 现场核对 VAE dtype。** 重建的归档 VAE wrapper SHA 为 `b890a0e9a5558dbdaa8d3cc37ae2a6d4e4dc22305509b017c57043c20625eaf9`；pipeline 只能重建到 `99262a6f10e614182fc8af18c46cfe7634add07dd9fba69c633a9b2d6b4aa435`，**不是**私有最终 `f4be02f3…`。因此不从归档推断运行中一定失败。归档 unpack 保留 Half，streaming pipeline 直接转交；VAE 在进入投影前按 latent 的输入 dtype 还原归一化。发布 Larry 则明确在双 VAE 前 `.float()`。执行归档 [DAC `decode`](../artifacts/diagnostics/round137/native_sources/dac_audio_vae.py#L211-L225) 到第一个**合成** FP32 Conv1d：原 Half 被类型门拒绝；输入先精确扩到 FP32 后可到达合成投影出口，Half 回转逐位不变。先用 Half 去归一化再扩宽并不等价：在一组**合成**均值/标准差的小样本上，分别差 4,032/4,032 视频 FP32 字（max `0.0017309188842773438`）、192/192 音频字（max `0.0017294883728027344`）。这些不是 checkpoint 的误差；不在本轮加入上线 cast。真机先核对最终私有 unpack→两路 decoder 入口与 autocast、VAE 参数 dtype；如仍存在该连接，单列 Larry 候选终态扩宽对照和精度决策，不改六步 Half 状态，不改通用 VAE 或让 BF16 回退。

**归档核验记录。** 原先用同版 patch 脚本的选定字面量可重建 branch；尝试进一步拼接 pipeline diff 时，格式未计入归档的空 context 行，首次两次 parser 预检拒绝，按 hunk 长度与原文上下文修正；三件输出全 SHA 核定。尝试将中间 pipeline 直接接通 common overlay 被入口 SHA 拒绝，保留该拒绝，不把中间件当成最终私有源码。CPU 测试只执行读入并核验过的选定源码，不写 runtime、不启用 overlay。

## Pika Ref2VA #24

[实验登记](https://github.com/lvyufeng/h3-910a/issues/24#issuecomment-7345003374)。仅单图独立 Ref2VA，基座 `42ed227ee7df40d41602854ae760620d6eb651fe`，adapter SHA `eef684ba1258f0cdbbbda6128188ad2688417f2eb17ff875375e74a32b6d61b5`，Pika 源 `f961d7ed09a5932b7533559211b7d233e8f1c8e8`，本轮不加载权重。与 FL2VA 或 Singularity 的制品和运行回执分开。

- **Keep 单图已编码边界的 CPU 接线。** [新探针](../artifacts/deploy/variants/pika/pika_ref2va_native_cpu.py)执行公开 `vllm-omni@8656334235dcd1c034dc61443fbcf6e3c4550ce3` 的 Ref2VA block packer、`MiniMaxH3DenoiseBranch` 和 phase-0 条件写入。输入为已编码 FP32 `[1,1,24,H,W]` 图和单独的 BF16 prompt；视觉 tag 不改变文本行的归属。沿用 Pika 的 `S+7919` 一次固定条件加噪、`S` 视频→音频两次初值和 `S+1` 十次目标重加噪，不采用 Omni 默认条件噪声、原生 Euler 或 FL2VA sampler。主用例 71 有效／128 对齐行，六次 FP32 scatter、FP64 位置、双时钟、mask、立体声行序及两路末态与独立 CPU 算术逐位一致；另验证扩到 192 行不改变末态。图像预测前缀先丢弃（包括夹入的 NaN）；目标预测仍须有限。
- **拒绝把旧坐标公式当成普遍逐位等价。** 对参考 `46×254`、目标 `[2,46,254]` 的边界用例，旧 `area ** 0.5` 在本机比 NumPy 参考多 **2,286/26,316** 个 FP64 字差（参考 762、目标视频 1,524，最大 `1.7763568394002505e-15`）。只在新单图诊断显式使用 `sqrt`，与公开 Omni 及 Diffusers 参考的 8,772 个有效行坐标逐位一致，8,832 对齐行；历史默认和其他参考布局不变。零速度下的末态比较不证明实模型对 FP64 差异不敏感。不打开 Ref2VA native sampler gate，不接服务或实际参考生产者。

## 回归与恢复条件

CPU 检查使用 Python 3.12.3、Torch 2.10.0+cpu、NumPy 2.3.5，单线程和有限进程预算。无真实冷/热时延、rank-max、设备 HBM、kernel/copy/collective 或质量新数据；不把 CPU 回归时间当服务性能。

| CPU 套件 | 基线通过／跳过 | 本轮通过／跳过 |
| --- | ---: | ---: |
| Community 全套 | 165／1 | 173／1（8 项 Larry 新增；原 1 项缺私有 source fixture） |
| Pika 全套 | 433／13 | 441／13（8 项 Ref2VA 新增） |
| 通用媒体与部署回执 | 179／0 | 179／0 |

Project #10 仍缺 `read:project`，活字段未读未写；[#21](https://github.com/lvyufeng/h3-910a/issues/21)、[#24](https://github.com/lvyufeng/h3-910a/issues/24)、[#28](https://github.com/lvyufeng/h3-910a/issues/28) 持续 open，已分配 `lvyufeng` 且 native blocked-by 为空。历史 `ts-58/88` 的最新只读探针 SSH `Permission denied (publickey,password)`、两者仍在 dormant 池；owned 空闲只有 4090，`ts-217` 有 15 个计算进程。无此任务租约，不使用其他任务的租约、不以编号 910B 替代。恢复 Project 访问、同代主机授权/认证及 live claim 后，优先核对 Larry 两路 VAE 输入实际精度，再做 8 rank 实际 hooks、6 次完整前向、双 VAE 及有声样片验证；Pika 单图须单独验证私有 producer、trunk/adapter 与真实六步输出。
