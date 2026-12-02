# FastH3 V2：原生 padding 与本地 VAE 的 CPU 验证

[Issue #26](https://github.com/lvyufeng/h3-910a/issues/26) · [部署主任务 #21](https://github.com/lvyufeng/h3-910a/issues/21) · [八项部署矩阵](h3-910a-variant-deployments.md) · 2026-12-02（北京时间）

**Keep 两条离线回归；Reject 仅修改 `impl_overrides` 即可启动 V2。** 固定 `FastVideo/FastVideo-FastH3-8-Step-V2@3da2ddfe1954d9cda4c05b643dc0f26007a655c5`：仅 T2VA，8 次真实模型评估／9 个 sigma 边界、video/audio shift 10/3、D128 tile64、0.8 sparsity，主项稀疏、压缩 gate 使用全部块。不改 Omni PDD-8、原生 H3、文本 refiner 或 #11 精度门。

## Gated 主块的有效长度

对 [公开 vLLM-Omni 源 `8656334`](https://github.com/vllm-project/vllm-omni/tree/8656334235dcd1c034dc61443fbcf6e3c4550ce3)，新增四份逐 Git blob / SHA-256 核验的源码：[packing](../artifacts/deploy/variants/fastvideo/upstream_vllm_omni/vllm_omni/diffusion/models/minimax_h3/packed_sequence.py)、[denoise branch](../artifacts/deploy/variants/fastvideo/upstream_vllm_omni/vllm_omni/diffusion/models/minimax_h3/denoise_loop.py)、[metadata](../artifacts/deploy/variants/fastvideo/upstream_vllm_omni/vllm_omni/diffusion/attention/backends/abstract.py) 和 [Attention](../artifacts/deploy/variants/fastvideo/upstream_vllm_omni/vllm_omni/diffusion/attention/layer.py)，见 [PROVENANCE](../artifacts/deploy/variants/fastvideo/upstream_vllm_omni/PROVENANCE.json)。运行这些源码中相关方法的 AST；平台、线性投影和无 SP 策略是 fixture，未构造完整模型。

- **基线复现：** 仅覆盖 `forward_npu` 后，原 [FastVideo backend](../artifacts/deploy/variants/fastvideo/upstream_vllm_omni/vllm_omni/diffusion/attention/backends/fastvideo_vsa.py#L114-L135) 的 `supports_packed_mask_free()` 仍只接受 CUDA；[H3 原生生产者](../artifacts/deploy/variants/fastvideo/upstream_vllm_omni/vllm_omni/diffusion/models/minimax_h3/minimax_h3_blocks.py#L394-L485) 因而生成 `[1,S]` 布尔 mask。这条请求在 `Attention` 的 mask 能力检查处拒绝，尚未进入稀疏执行。
- **候选 CPU 证明：** [测试注入点](../artifacts/deploy/variants/fastvideo/v2_native_backend_proof.py#L127-L234) 仅在合成实例的 50 个主块上一起绑定 backend 能力和 impl，不改 registry/启动器，两个文本 refiner 实例不换。原生方法传出 `PackedPaddingMetadata`、一个目标视频 span、文本/双声道音频 prefix 及 gate。小形状 Half `[1,192,7,128]` 的 158 行有效；Q/K/V/gate 只把有效行传入原有有界稀疏执行器，随后恢复 34 行正零。把四个输入的 34 尾行改成 NaN，整个输出仍逐位相同；把有效 gate 置零，输出发生变化（诊断，不作候选替代）。另测 192/192 已对齐结构。7 个 head 只复刻 TP8 的单 rank **形状**，不证明任何 TP/HCCL；50 个实例只计绑定，不计 50 层执行。
- **Fail closed：** 校验 `[0, valid, physical]` 和 `[0, valid]` 累积视图、精确单文档和 target extent；拒绝错误 dtype/设备、缺 gate、多文档、非本地策略、ring/KV/schedule/PDD。失败不调用 dense；不挽救 CUDA 启动检查。原 `check_serving_contract` + TILE64 resolver 的源码测试仍观察到 `require_fastvideo_sparse()` 尝试导入 CUDA 依赖后报错（缺失依赖是 fixture）。
- **大形状仅规划：** 864×480/124f 的合成 49 文本行、207×2 音频行、14,985 视频行，共 15,448 有效 / 15,488 对齐；8 个 prefix block、280 个 video block，保留 56 个目标视频块。7×D128 规划为 2,016 个 `(head, query block)` 单元，保守单 chunk scratch 估计 63,239,311 B、低于 64 MiB，**没有申请这些设备内存或执行大形状 attention**。估算不包含整模型 HBM，也不构成时延结论。

## 独立双 VAE 本地解析

[源码渲染器](../artifacts/deploy/variants/fastvideo/v2_local_vae_handoff.py#L158-L183) 按 SHA `3c879821f8dc0c4d3f3df8c607fd0ba13cc042c9409b4007eb0b9e68af2707e9` 匹配公开 `FastH3CheckpointSpec.resolve_native_vaes`，只返回候选源码字节，不写 runtime。精确登记的 V2 canonical root 验历史 R324 组装回执 `f6fa36c5f80eb9283b30b9fbbb795c03c1ee17ace923141bc7ddbb31f3673069`、原两份发布 JSON、VAE 修订 `9bfb6693f2cf6de171db46d1aa586f67d773a1da`，按发布身份复核该目录的 18+13 个组件文件；返回两目录共同父路径。无需伪造 `provenance.json`；登记范围内失败即拒绝、不走下载；未登记的 V2 和 Omni/PDD 保留原来的 revision、解析路径和下载行为。[回归](../artifacts/deploy/variants/fastvideo/tests/test_v2_local_vae_handoff.py) 只用临时合成小文件和下载哨兵。未重读真实 R324 资产；没有执行双 VAE decode 或验证已安装 worker 的源码。

## 复验范围和剩余门

- FastH3 V2 全套从基线 **283 通过 / 2 跳过**（`deb3388`）增至 **307 通过 / 2 跳过**（309 项），新 dispatch 10/10、本地 VAE 14/14；通用媒体/部署回执 **179/179**。跳过项为仅无 Torch 时适用的 refusal 测试与未提供的历史小元数据 fixture。Python 3.12.3、Torch 2.10.0+cpu、NumPy 2.3.5。初次 dispatch fixture 拆 AST 漏掉原生类 flags 和 `BASE_SCHEDULE_KEY`，补齐后回归；VAE 负例最初错误处理嵌套目录，改用临时角色目录后重跑。均未改 vendored 方法、算子或验收阈值。见 [manifest](../artifacts/deploy/variants/fastvideo/manifest.json) 的源码清单。
- 已有真 910A 证据限于 [R324 组装 14 个分片、688 BF16 张量和 65 个复用组件](h3-910a-variant-r324.md) 与 [R323 D128 小形状两条算子诊断](h3-910a-variant-r323.md)。后者两候选相差 **73,479 个 Half 字**，不自动接受。此次逐位相同的是同一 CPU 路径改变结构 pad 数据前后，不是 BF16→FP16、发布 kernel、NPU 或跨卡等价。
- 实机仍需取回 Project #10 读写（当前凭证缺 `read:project`）、同代已获准的真 910A 租约，核入机源码、私有 V2 启动和 FP16 转换、50 个真实 gate、完整 TP 分片/物理组；先对带 padding 的真实尺寸单块比较数值，再跑原 8 次评估与双 VAE。`plan_v2_launch` 继续拒绝，不能换成稠密主块，也不能改用编号 910B 或 Omni PDD-8。
- 本轮未申请卡、无新作业或媒体，未读/传真实权重，无 cold/warm/rank-max、kernel/copy/collective 或 HBM 新测量。**总计仍 4/8 真 910A 有声结构冒烟、0/8 通过生产资格。**
