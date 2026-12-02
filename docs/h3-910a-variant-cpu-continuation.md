# 910A 候选续跑：三个 CPU 接口回执

[主任务 #21](https://github.com/lvyufeng/h3-910a/issues/21) · [版本矩阵](h3-910a-variant-deployments.md) · [R324 实机记录](h3-910a-variant-r324.md) · 2026-12-02（北京时间）

本轮只做本地源码、回归与公开发布源核对，从 `c5e210f` 续接。无新 NPU 作业、无租约、未加载或转移真实权重、未生成媒体。现网 MiniMax-H3 和 FastH3 Omni 不动。仍是 **4/8 真 910A 有声结构冒烟、0/8 完整生产验收**；下面的合成回调或 CPU forward 均不增加这个计数。

## LightX2V #22

- **Keep 探针修复，未确认 NPU 复现。** [v1.0 文本探针](../artifacts/deploy/variants/lightx2v/runtime_overlay/text_repeat_probe.py#L194) 原先拒绝 [私有 Turbo 启动器](../runtime/serve_h3_variant.sh#L130-L137) 实际设置的 `VLLM_OMNI_910A_TEXT_HF_MATH=1`。现在先校验 FP16、同一组 0–7 卡及 fused act/norm 选项，不改启动器，也不把 Hugging Face 兼容选项当 Ascend HF32（matmul/conv HF32 维持关闭）。仍拒绝实验的 FP32 Linear 和 KV padding 开关。校验真实 encoder/preprocessing 源 SHA，记录实际绑定的 RoPE、encoder attention 和 functional SDPA 指纹，以及 native gate 是否读到该开关；探针结束核对绑定还原和环境未漂移。实际运行时绑定/stream 不能从环境一致外推为原 R323 服务过程等价。
- 原 v1.0 动态 LoRA `1bdabc2e9fce20b1db563b96bcf6e46adcad4c1964f423676436bf266cc7416c`、真实同进程 864×480/124 帧、seed321、4 NFE 不变。文本检查分别保留原 CPU BF16 `encode_ids` 和 CPU FP16 转换镜像；后者不是实服务广播。下一步在有租约的同代主机执行 TP8 诊断并用固定条件隔离 DiT、VAE；v1.2 独立测。没有定位出新数值分歧根因。
- **Reject 离线合并后端逐位相同的笼统结论。** 扩展执行已有 [CPU 合并测试](../artifacts/deploy/variants/lightx2v/tests/test_compose_v12.py#L269-L285)，在未改的 `c5e210f` 合并代码和测试上复现 NumPy/PyTorch 的 1/48 FP32 字差（`be781773` 对 `be781774`，最大绝对差 `1.4901161193847656e-8`）；同一小 fixture 转 Half 为 0/48 字差，不构成整权重/动态 LoRA 等价。保留原断言和合并实现，未应用合并制品或调整容差。

## HyperFlow #23

- **Keep CPU 双时钟接口。** [Torch 输入桥](../artifacts/deploy/variants/hyperflow/hyperflow_torch.py#L460-L579) 旧版校验 `step` 后忽略它，并把所有步的 video 时间对交给单次 forward。现按当前步、音视频分别构建 FP32 `(t,r)` 时间对与 int64 反查索引，保持 `[text, keyframe, target audio, target video]` 顺序。含视觉 tag 的文本行仍用视频目标时间；参考行的 `t=r=max(video_t,keyframe_noise_aug)`。按 pair 去重，首步共享 `t=0` 时保留不同的 `r`，第六步两路 `r=1`。保留 FP64 坐标及原样 FP32 媒体行，拒绝 padding、错设备或错行序；非 CPU 在读取张量前拒绝。
- [公开精确发布源码](https://github.com/Video-Rebirth/hyperflow-h3-flash/blob/dc67ea77de7795a570a41f98dc97e48f66a5828b/src/hyperflow_h3_flash/blocks.py#L75-L104)，权重身份仍为 `VideoRebirthAI/hyperflow-h3-flash@6834923e1a9ca4d15a2349a622b6677bea1404cb` `fl2va_bf16`，本轮没有加载。 [独立 Torch oracle](../artifacts/deploy/variants/hyperflow/test_hyperflow_torch.py#L289-L455) 对有/无 keyframe 逐位核对全部 6 步，另用小型合成模型确认音画两个 head 消费这组输入。不是整模型或真实采样。下一步核对 native scheduler 的实际 `t`、任意长度 padding 和 encoder/双 VAE，以和 R323 TP/HCCL 数值差分开的新门验收。

## Pika Ref2VA #24

- **Keep CPU 单图边界。** [单图探针](../artifacts/deploy/variants/pika/pika_ref2va_cpu.py#L85-L224) 接已编码的 FP32 `[1,1,24,H,W]` latent，不接像素或 FL2VA keyframe。按[原版 RNG](https://github.com/Pika-Labs/Pika-H3-Flex/blob/f961d7ed09a5932b7533559211b7d233e8f1c8e8/src/pika_h3/core/evaluation.py#L24-L46) 和[条件混合](https://github.com/Pika-Labs/Pika-H3-Flex/blob/f961d7ed09a5932b7533559211b7d233e8f1c8e8/src/pika_h3/core/wrapper.py#L80-L94)，在外部 shape 用 `seed+7919` 抽一次再 pack；`t=.999` 是 99.9% clean latent、0.1% 噪声。6 次合成回调保留相同 anchor，独立 BF16 prompt 保持原 dtype；seed `S` 两次初始 draw（视频→音频），seed `S+1` 十次只给目标行的 re-noise。
- [独立 CPU oracle](../artifacts/deploy/variants/pika/tests/test_pika_ref2va_cpu.py) 对测试 fixture 的每步张量、position/mask/role、末态音画 latent 检查逐位相同，拒绝非 CPU、错误模态及继承 default device。扩展回归曾发现原 native 拒绝文本丢失 `build_ref2va_packed_sequence`/`G2`，已保留确切诊断关键字并回跑，不改拒绝条件。官方 base 仍为 `42ed227ee7df40d41602854ae760620d6eb651fe`、独立 adapter `eef684ba1258f0cdbbbda6128188ad2688417f2eb17ff875375e74a32b6d61b5`。当前 native Ref2VA 仍关闭：没有实 VAE 编码、没有验证私有 producer / runtime RNG / TP 或 LoRA 命中，先证实际独立 trunk 加载和单图 FP32 条件，再跑真机六次前向及出片。

## 回归与下一道门

| 本地核对（Python 3.12.3、CPU Torch 2.10.0、NumPy 2.3.5） | 通过 | 跳过 | 失败 |
| --- | ---: | ---: | ---: |
| Turbo 文本探针（可不依赖 Torch） | 20 | 0 | 0 |
| HyperFlow 全套 | 253 | 1 | 0 |
| Pika 全套（含 7 个新单图回归） | 417 | 13 | 0 |
| 通用媒体/部署回执 | 179 | 0 | 0 |
| Turbo 原有全部测试，单列基线问题 | 116 | 3 | 1（原 CPU 合并 exact 断言，见上） |

本轮无 cold/warm/rank-max、HBM、kernel 或 collective 新数据，不替换历史值。GitHub Issues 可追踪，Project #10 活字段仍因凭证缺 `read:project` 未读未写；硬件启动须恢复 Project 读写并取得已获准真 910A live claim。下一条仍可做的离线开发：FastH3 V2 把 gated 主块的 backend 能力与 native packed suffix padding 一起验证，文本 refiner 原路径不动；不能只改 `forward_npu` 类、不传 padding，或放开 dense fallback。Larry 实机复验仍按 [R324 恢复入口](h3-910a-variant-r324.md#2026-12-02-恢复larry-packed-写入修复只做本地验证)。
