# Community H3：两条独立、可执行的第一阶段

**状态：pinned runnable preparation candidate，不是已验收 NPU 服务。** 不改原生档、不复用 FastH3 ID、不把社区风格或 NVIDIA 展示时延当成 910A 结果。代码会在**明确指定的 Linux 准备服务器**读取已有制品并写出新 native HF 13-shard trunk；开发机只保存 JSON header、README 与少量代码，**没有下载权重 tensor payload 或媒体**。

## 精确制品与来源

| 独立 alias | 固定制品 | LFS SHA-256 |
|---|---|---|
| `minimax-h3-singularity-v2-ref2va` | [WarmBloodAban/Minimax-h3_Singularity@1259cf16cd0b655ba691a32fb46a409142762972](https://huggingface.co/WarmBloodAban/Minimax-h3_Singularity/tree/1259cf16cd0b655ba691a32fb46a409142762972)，`Minimax-h3_Singularity_ref2va_v2_bf16.safetensors`，66,280,498,488 B | `38a30cbf0f29fe143a9a8f3508136b8d437b7b8f71ec93a74fed8bea3333c739` |
| `minimax-h3-larry-v4-600-ema-fl2va` | [larryvrh/MiniMax-H3-Turbo-Lora@43a74557ac3f6539db8e0f2a959d03feb7a81480](https://huggingface.co/larryvrh/MiniMax-H3-Turbo-Lora/tree/43a74557ac3f6539db8e0f2a959d03feb7a81480)，`minimax_h3_turbo_v4_step600_ema.safetensors`，779,849,816 B | `5f3a626cd72c93a8b9318d6760c510bc5092d2ab13aaba1f932c5bab07a416d3` |

官方 base/config/index 固定 [MiniMaxAI/MiniMax-H3@42ed227ee7df40d41602854ae760620d6eb651fe](https://huggingface.co/MiniMaxAI/MiniMax-H3/tree/42ed227ee7df40d41602854ae760620d6eb651fe)。Larry 只在**原始 FL2VA**上准备；不偷偷与 Singularity 融合，不接 INT8/FP8、pruned、curve、VSA 或额外 LoRA。Singularity 只用完整 V2 BF16 源，不选择名称相近的 V1.3、INT8、pruned 或派生 LoRA。

初次主站请求 HTTP 429，镜像 raw 路径的本地请求 HTTP 403；改用固定 revision 的 mirror resolve/API 后取得 metadata。所有小文件都有 SHA-256/Git blob pin；完整 LFS 文件的本地 SHA 只有在指定服务器 `--apply` 时才验证，不把远端 LFS 声明冒充本机权重验收。

## 真实 topology：不是按文件名猜测

- Singularity header **535 tensors = 522 BF16 + 13 F32**，每个键都有 `model.diffusion_model.` 前缀；50 DiT block、2 refiner、hidden 5376、56 heads × 128、FFN 14336、time 2688。没有 `adaln_t_table`、低秩 curve 或量化 scale。
- Larry header **518 BF16 tensors = 259 A/B pairs**：208 rank-64（52 组 qkv/out/fc1/fc2），51 rank-16（50 block AdaLN + final AdaLN）。原生 `blocks.*` 名称，**不是** LightX2V 的 `transformer_blocks.*.to_q` 格式；没有 `.alpha` tensor，作者明确 `alpha=rank`、`W_eff=W+B@A`、strength 1。
- 13 个 F32 tensor 为 patch/audio projections、time_embedder、两个 output heads 各 weight/bias 共 12，加 `rope.inv_freq`。这些**逐字节复制**，AdaLN 不误称为 F32 岛。
- Comfy/Larry QKV 行是连续 `[Q_all,K_all,V_all]`；当前 native checkpoint loader 期待每 head `[Q_h,K_h,V_h]`，加载时再重排为 runtime 连续。Singularity 完整 QKV、Larry **B 的行**都做正确逆置换；**A 不重排**，MLP fc1 保持 native gate-first、不做 Diffusers 半区交换。
- 布局证据：[固定 Comfy 模型源码](https://github.com/comfyanonymous/ComfyUI/blob/14b05228cef127ce529bc0c08660770d4af3e9a8/comfy/ldm/minimax/model.py) 的 Attention/MLP，及 [已封存 native loader](../../../diagnostics/round124/NPU_transformer_before124.py#L1382-L1439)。该 loader 用 grouped-QKV，不能把 Comfy 单文件简单换名就加载。

header 来自严格 HTTP 206/完整 `Content-Range` 校验的 **8-byte length + JSON header 两段**，只取 57,424 / 68,336 B JSON；[header receipts](sources/header_receipts.json) 与[实际 header](sources/singularity_v2_bf16.header.json)可复核。没有任何 tensor 值用于本地示例，测试全为微型合成值。

## 真实可运行部分

[prepare_community.py](prepare_community.py) 的两个分支都是真实 IO/张量程序，而不是只输出部署愿望：

1. `--apply` 前校验指定 Linux hostname、canonical 新输出目录、完整制品 size/SHA、exact header/dtype/shape/offsets，以及 base config。
2. Singularity：去固定前缀，按实际每个 tensor 作行流式 QKV 转换与 BF16→FP16；13 F32 原样。
3. Larry：对原始 **13 个 FL2VA base shard**逐个 size/SHA 校验，完整 535-key topology 验证；按 256-row chunk 真正计算 `F16(F32(W)+F32(B)@F32(A))`。259 对均参与，包括 51 个 AdaLN，scale=1，**没有在运行时 offload 权重到 CPU**。
4. 写新 13 shards、new size/SHA、正确 `metadata.total_size`、原 partition config/index，encoder/processor/VAE 等以指向原始资产的 symlink 复用；不会把它们修改为另一个任务。写完后原子发布，拒绝覆盖。persistent claim 与失败 partial/receipt 留存供核查，不自动删源或伪装成功。
5. [larry_sampler.py](larry_sampler.py) 是 pinned standalone 12/3 **dual-clock Euler**：video 使用 Δσv，audio 使用 Δσa × (已乘 slope 的 audio velocity / slope)。显式 velocity-contract 断言拒绝现代 `ModelSamplingAV` contract，防止 double shift。

**采样边界**：

- [Larry 作者 README](https://huggingface.co/larryvrh/MiniMax-H3-Turbo-Lora/blob/43a74557ac3f6539db8e0f2a959d03feb7a81480/README.md) 推荐 6–8 步，4 是最低实用值、快速大动作可能拖影，>8 可能过锐。这里**默认 6**，允许显式 4..8，不把 `step600` 当采样步数，不凭空默认 8。sigma 表与作者 `generate.py` 的算术逐点一致。strength=1，simple shifted grid。video/audio 独立初始噪声 seed/seed+1，NPU RNG 精确实现仍要单验。
- Singularity 不是蒸馏加速模型，**不设 few-step 默认**、不附作者另荐的 4-step Ref2V LoRA，完整 native Ref2VA schedule/CFG 由后续明确请求与 reference 固定。12/3 来自官方 Ref2VA model index/Comfy 默认，不伪称 Singularity README 提供了全套少步配方。
- 作者推荐的 Larry 路径是 activation-space `base(x)+B(A(x))`。作者也提供 low-VRAM merge；第一阶段准备器保留该**离线 merge algebra**作为显式数值候选。新增[推荐 activation-bypass 实现及单projection canary](<ACTIVATION_BYPASS.md>)独立接通全部259目标、TP映射与AdaLN cache恢复，**不走 merge 或 FlashGen fallback**。**FP32 merge+F16 storage 与 BF16 activation bypass 不逐位等价**；即使activation-bypass实现正确，FP16 NPU lane仍需相同输入的precision / blind quality门。

## 命令（不会自己下载或启动服务）

无权重的 pins-only 计划，可在本地运行：

```bash
python3 artifacts/deploy/variants/community/prepare_community.py \
  --alias minimax-h3-singularity-v2-ref2va
python3 artifacts/deploy/variants/community/prepare_community.py \
  --alias minimax-h3-larry-v4-600-ema-fl2va --steps 6
```

仅在**已获准的 Linux 准备服务器**，使用本地核验的 source/cache，Python 需 NumPy；路径与 hostname 必须由操作者显式给出，不能在 Mac 执行真实 apply：

```bash
python3 artifacts/deploy/variants/community/prepare_community.py \
  --alias minimax-h3-singularity-v2-ref2va \
  --artifact /srv/h3-stage/Minimax-h3_Singularity_ref2va_v2_bf16.safetensors \
  --base-model /srv/h3-stage/MiniMax-H3-pinned \
  --out /srv/h3-prepared/singularity-v2-ref2va-run01 \
  --expect-host DESIGNATED_LINUX_HOST --apply

python3 artifacts/deploy/variants/community/prepare_community.py \
  --alias minimax-h3-larry-v4-600-ema-fl2va --steps 6 \
  --artifact /srv/h3-stage/minimax_h3_turbo_v4_step600_ema.safetensors \
  --base-model /srv/h3-stage/MiniMax-H3-pinned \
  --out /srv/h3-prepared/larry-v4-600-ema-fl2va-run01 \
  --expect-host DESIGNATED_LINUX_HOST --apply
```

这里不提供伪装为已验证服务的 `serve` 命令。生成的目录是 native loader 可读的候选，不是 TP/shard/stream/attention binding 的通过回执。

测试：

```bash
# 系统Python无NumPy时明确skip数值测试；带NumPy的Python全部运行。
python3 -B artifacts/deploy/variants/community/test_community.py -v
```

已在 bundled Python 3.12.14 + NumPy 2.3.5 执行：**19 tests passed，0 skips**，见[最终回执](verification_final.json)；涵盖真实上游 header/代码 SHA、精确 target/rank、微型真实 safetensors IO、QKV 非平凡逆置换、LoRA B scatter、fc1 不交换、F32 特殊 bit 原样、溢出拒绝、两个分支的新目录发布/重跑拒绝、AdaLN 真合并与失败 partial/receipt 留存，以及逐步与 pinned 上游 sampler oracle 对照。新增测试首次遇到 NumPy lazy import 与 `os.uname` mock 的测试框架冲突，[失败回执](verification.json)保留；提前导入 NumPy testing 后全部通过，未以覆盖回执隐藏失败。**未在本机执行真实权重转换或 NPU 前向**。

### Larry 六步 CPU 复验

[专项回归](test_larry_packed_cpu_handoff.py)在内存重建并逐 SHA 核对归档的 Larry 私有 branch，使用公开 packer、合成 FP32 logits、seed 324/325 和两路发布时钟。原 Half 写 FP32 的冲突在两个模态分别复现；已有写入修复后，历史 864×480／124 帧对应的 **15,448 有效行**跑完六个 CPU 步，末态与发布算术逐位一致。CPU 不运行权重、TP 或实际解码。

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  timeout 120 python3 -B -m unittest discover -s artifacts/deploy/variants/community \
  -p 'test_larry_packed_cpu_handoff.py' -v
```

[验证回执](../../../../docs/h3-910a-larry-pika-cpu-handoffs.md#L7-L15)另区分归档音频 VAE 的 Half 输入／FP32 投影冲突与未测的最终私有版本。未改 live 解码；下一次真卡先核 VAE dtype，再复验已绑定的 259 个投影是否实际执行、六次前向与双 VAE 音画。

## 剩余 NPU 阶段（不能从单元测试跳过）

- 服务器逐文件 SHA 和 full conversion；明确 BF16→FP16 是可选社区档数值候选，禁止 BF16 fallback、HF32、溢出裁剪或静默丢弃 LoRA。
- Native TP-aware loader 真实加载 535 tensors；初始按 **8 卡 DiT TP2+USP4 / encoder TP8**，验证真正 shards 与两组 HCCS 0–3/4–7 的物理分组，不做“一个满模型叫 TP8”的替代，不开启运行时 CPU offload。
- 刻意接通 Larry sampler 或适配 native velocity contract，观测真实 6 次 denoiser forward；现代 ModelSamplingAV 不再手工 shift。验证 AdaLN merge 确实进入已加载权重，禁止旧 cache。
- Singularity 先单参考 Ref2VA；Larry 先匹配 FL2VA/T2VA。核验 condition packing/RNG、完整 MP4 与应有立体声音轨、两种片长/实际帧数、质量盲评，再测 cold/warm/rank-max latency、各 rank 峰值 HBM 和吞吐。
- 不根据“能出片”自动开放 registry/gateway；这里 `npu_validated=false`、`service_enabled=false`，没有 claim、远端进程、GitHub 写入或 commit。Issue #21 / Project 更新由 lead 负责。

## 上游代码与许可

[sources](sources/) 是小型、逐 hash 固定的审计参考，**不自动 import/exec** 其中的 CUDA 生成脚本。Larry generate SHA-256 `ca8d2f18c71c062f21739e321374e71a451e0db3884327cb6711e973d40f9555`；node code @`4274783a23afcfdbea3b4876cb79effd6c510785` SHA `a22f222f11dfc337552371f7f288bf5928cb1fa80a6afb3f24075a8315d02f06`（含 reference/AdaLN row 修复）；Comfy model @`14b05228cef127ce529bc0c08660770d4af3e9a8` SHA `882c280b05aa60cd17f231e5e2389b921b52880fb3b4e23574c0aba5f2bd5024`。模型卡标 Apache-2.0 不代替底层 MiniMax 许可和部署地域/商用条款；Comfy 源码还受其[上游 GPL 许可](https://github.com/comfyanonymous/ComfyUI/blob/14b05228cef127ce529bc0c08660770d4af3e9a8/LICENSE)约束。来源代码仅作可追溯审计，不将 license 接受自动化。
