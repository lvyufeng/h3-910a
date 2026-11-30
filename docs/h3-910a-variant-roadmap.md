# 910A 上的 H3 加速版本开发计划

**2026-11-30，选型与分工阶段，尚未启动模型移植或实机验证。** 以 [Issue #21](https://github.com/lvyufeng/h3-910a/issues/21) 和 [Project #10](https://github.com/users/lvyufeng/projects/10) 跟踪。先按公开使用信号、效果证据和用户能用到的能力选版本；**现有 loader 是否支持不参与选型**。适配难度只决定任务分工、时间预算和验收顺序。

目标是三类独立档：**高质量原生档、低延迟草稿档、少卡高吞吐档**。现有 `minimax-h3` 和 `minimax-h3-fasth3` 保留；原模型 49 次前向验收口径、数值约定和现网不改动，不给原生档静默套 LoRA、换权重或减步。可选档按实际 checkpoint、任务和采样契约赋予稳定的独立 ID，只公布已验收能力。

## 1. 公开使用与质量证据

2026-11-30（北京时间）在 Hugging Face 模型索引查询 `MiniMax-H3`、`H3-Turbo`、`FastH3`、`HyperFlow-H3`、`Pika-H3` 等，再查单仓 API、GitHub、ComfyUI 和作者发布说明。`downloads` / `likes` 是快照：按[统计说明](https://huggingface.co/docs/hub/models-download-stats)，下载数是仓库查询文件请求计数，可能含 HEAD、自动化和不同格式，**不是独立用户数、单个权重下载量或全网装机数**。不把同一模型的原版、单文件和量化镜像相加。GitHub 星数是项目级，不能分配到某个权重。没有找到覆盖下列精确权重、同 prompt、同输入和同解码条件的第三方排名；厂商精选视频、局部指标和 GPU 时延分别引用，不替代我们自己的质量盲测。

| 仓库／家族（不是单权重） | HF `downloads` / `likes` | 对选型有用的证据 |
| --- | ---: | --- |
| [MiniMax H3 原版](https://huggingface.co/MiniMaxAI/MiniMax-H3/tree/12253298adb81e36757eabebb81d2ba1c0cc70cc) / [Comfy 发行包](https://huggingface.co/Comfy-Org/MiniMax-H3/tree/4b53a35191437de05370da548e59aeabe2a5a09a) | 5,776,058 / 7,512；33,366,602 / 2,912 | 现有原生质量对照；Comfy 大仓的总量不能归给某个 Turbo LoRA。 |
| [LightX2V Turbo](https://huggingface.co/lightx2v/Minimax-h3-Turbo/tree/ff0edf44b7a96e1b1b4a0c84287dfe9f6a7d133e) | 1,852,646 / 1,256 | 本次采样中有较强的加速家族采用信号；[发布者的 v1.2 对照](https://huggingface.co/lightx2v/Minimax-h3-Turbo/blob/ff0edf44b7a96e1b1b4a0c84287dfe9f6a7d133e/README.md)给出 8 步 v1.2、v1.1、Pika 6 步和原版 29 步的精选难例，不能据此断言 v1.2 全面更好。 |
| [HyperFlow H3 Flash 14B](https://huggingface.co/VideoRebirthAI/hyperflow-h3-flash/tree/6834923e1a9ca4d15a2349a622b6677bea1404cb) | 1,069,070 / 380 | 厂商给出多个 RTX/H200/B200 的时延、显存和 [音画样片](https://www.videorebirth.com/lp/hyperflow-flash)。~13.7B FL2VA / ~13.9B Ref2VA 是实际压缩后的 DiT，不只是减步；整条链显存不等于 DiT 文件大小。 |
| [FastH3-8-Step-V2 的 Comfy 打包](https://huggingface.co/FastVideo/FastVideo-FastH3-Comfy/tree/ec1e3aa374a91c57b0b94a1623b7e657c0498cf2) / [上游 V2](https://huggingface.co/FastVideo/FastVideo-FastH3-8-Step-V2/tree/3da2ddfe1954d9cda4c05b643dc0f26007a655c5) | 588,867 / 170；1,308 / 143 | 打包家族含多个精度和组件；V2 是纯文生 DMD2，8 次前向、video/audio shift 10/3、训练使用 VSA 80%。作者说明困难动作、细节和部分音频可能弱于原版。 |
| [FastH3 Omni 的 Comfy 打包](https://huggingface.co/FastVideo/FastH3-Omni-Comfy/tree/82eff2a6eee6c962846879f4bab52610a4df24d3) / [现网所用 FP8 来源](https://huggingface.co/FastVideo/FastH3-Omni-FP8/tree/aa4da103b67bced87d08ae917fc92559eff9c818) | 430,365 / 213；504 / 3 | 同一 Ref2VA PDD-8 家族的不同发行方式；我们已有离线 FP8→FP16、dense TIK FA 的 910A 出片证据，不把上游稀疏时延认作本机成绩。 |
| [Pika H3 Flex](https://huggingface.co/Pika-Labs/Pika-H3-Flex/tree/ca45d99f9b1d1859ffb9dc1cd6bfaaa994257f56) / [Pika Flex Turbo LoRA](https://huggingface.co/Pika-Labs/Pika-H3-Flex-Turbo-LoRA/tree/dcacd93a50f714ba1cd61c7ca2cc5f65e9a1ec60) | 180,956 / 723；222,459 / 212 | 原 Flex 有 Comfy/Diffusers/FastVideo 集成，[发布者的人工评测](https://pika.art/blog/pika-h3-flex-research)与样片支持把复杂镜头、音画和多参考列为优先评估项；其模型卡明确展示片不是 release 验收。Turbo 仓是融合衍生 LoRA，不能把两者合并计数或混用采样。 |
| [Larry Turbo](https://huggingface.co/larryvrh/MiniMax-H3-Turbo-Lora/tree/43a74557ac3f6539db8e0f2a959d03feb7a81480) / [Singularity](https://huggingface.co/WarmBloodAban/Minimax-h3_Singularity/tree/1259cf16cd0b655ba691a32fb46a409142762972) / [融合 Turbo INT8 ConvRot](https://huggingface.co/MATLOWAI/minimax-h3-fused-turbo-int8-convrot/tree/8a8dffaa0cd99c6184833ae0a3b4e9b0089c17b3) | 188,652 / 1,294；1,122,810 / 1,032；423,194 / 322 | 热门社区对照，不因现有 loader 排除。Larry v4 官方说明快速大动作 4 步可能拖影，建议 6–8 步；Singularity 是调风格/动态的混合微调，不等于可直接提速；融合 INT8 需要单独确认任务、权重血缘、量化和许可证。 |
| [PAI H3-Acc LoRAs](https://huggingface.co/alibaba-pai/MiniMax-H3-Acc-LoRAs/tree/335001fb9e5455d68a0caa18ec2e319072150328) | 41,518 / 280 | FL2VA / Ref2VA 两个 8 步 PDD LoRA，值得作为后备，不是现有 FastH3 Omni 整模或普通 8 步低秩适配器。 |

第三方明细示例：[RTX 5090 上的 Pika LoRA 精度对照](https://github.com/haideraqeeb-intellifai/pika-lora-quantization-benchmarks/tree/d2abd92c4c93837af894fd7fe5f7d3366c3e2e53)保留原始输出和度量，但仅比较 Pika 在同一个 INT8 主模型上的不同精度，**不能**给 Turbo/Pika/HyperFlow 排画质名次。[vLLM-Omni 的同机控制特性示例](https://github.com/vllm-project/vllm-omni/blob/8656334235dcd1c034dc61443fbcf6e3c4550ce3/recipes/MiniMaxAI/MiniMax-H3.md#L1882-L1906)每个单元格只有一次 H200 请求，且比较的是引导帧、续写接缝等指标，不是通用画质排行。`minimax-h3-ascend` 的 2×64 GiB 卡为带编号 `910B`，公开资料只写简称、尾号未核；[它的 20–25 s](https://github.com/zhenhanchen1-cyber/minimax-h3-ascend/blob/14363607c8801458b27ce9f87f1c6d3dc7528247/README.md#L59-L68)不进入本项目 910A 性能预期。

## 2. 开发版本：先做什么，后做什么

| 顺序 | 选定版本 | 先实现／验证 | 为什么选它 |
| --- | --- | --- | --- |
| **保留** | **原生 H3 / FastH3 Omni Ref2VA PDD-8** | 保持现网和独立 ID。FastH3 后续补短片无缓存和同任务的 10 秒、并发回执。 | 不把现有能力重做一遍；这是原生和参考草稿的质量／速度对照。 |
| **首批 A** | **LightX2V FL2VA Turbo v1.0 768p 4 步**、**FL2VA Turbo v1.2 768p 8 步** | 两个产品档，各验首帧、首尾帧与纯文生。4 步先用有完整公开配方的 v1.0（6/3 shift）建对照，再比较 v1.2（6/3）及契约核实后的 v1.3，只上架一款 4 步权重。8 步 v1.2 用 12/3，另有 rank-16 AdaLN 支路；8 步 v1.0 是备选对照。 | 优先补最常用场景的**快档 / 平衡档**。8 步优先 v1.2 是基于发布者的难例对照，最终由盲测决定，不把它误当 v1.0 改步数。[权重与采样规格](https://github.com/vllm-project/vllm-omni/blob/8656334235dcd1c034dc61443fbcf6e3c4550ce3/recipes/MiniMaxAI/MiniMax-H3.md#L1525-L1573) · [4 步 v1.3 发布文件](https://huggingface.co/lightx2v/Minimax-h3-Turbo/blob/ff0edf44b7a96e1b1b4a0c84287dfe9f6a7d133e/minimax_h3_fl2v_turbo_4step_v1.3_768p_bf16.safetensors) |
| **首批 B** | **HyperFlow H3 Flash 14B FL2VA，6 步** | 先用发布的非量化分区在指定服务器做 FP16 移植，保留该分区规定的 FP32 张量；实现双时间条件与独立采样表。先 8 卡，再 4 卡实证，再双 4 卡。Ref2VA 和 4/8 步后续单验。 | **真正的少卡候选**：官方已公开未量化 FL2VA 27.4 GB 权重，允许先避开不确定的 W8A8 指令；有较强使用信号且同时缩减权重和每步计算。[发布结构和步表](https://huggingface.co/VideoRebirthAI/hyperflow-h3-flash/blob/6834923e1a9ca4d15a2349a622b6677bea1404cb/README.md#bf16-unquantized-weights) |
| **首批 C** | **Pika H3 Flex 原版 6 步** | FL2VA/T2VA 先通，Ref2VA 另加载匹配适配器，先单图再多模态。依该分区的 `renoise` 六次前向，视频/音频 12/3；FP32 adapter、BF16 conditioning 与 910A 用 FP16 的差异作为首要门。 | **质量与多参考候选**。不是为了用最少步压单条时间；不承诺云端 4K 或音频 stems。[FL2VA manifest](https://huggingface.co/Pika-Labs/Pika-H3-Flex/blob/ca45d99f9b1d1859ffb9dc1cd6bfaaa994257f56/fl2va/manifest.json) · [开源集成](https://github.com/Pika-Labs/Pika-H3-Flex/tree/f961d7ed09a5932b7533559211b7d233e8f1c8e8) |
| **第二波 D** | **FastH3 V2 8 步纯文整模** | 做独立 T2VA ID 候选；保留 8 次实际前向和 10/3 shift。先验训练对应的 VSA tile/gates、路由、相同参考数值和 NPU TIK/TBE/AscendC 实现；无支持时可单列 FastH3 V1 Dense 4 步对照，而非关掉 VSA 后把结果当 V2。 | 补独立纯文生蒸馏整模，Comfy 发布较活跃；与 A 同任务比较，只有速度或画质在同预算下有优势才上架。[V2 采样契约](https://huggingface.co/FastVideo/FastVideo-FastH3-8-Step-V2/blob/3da2ddfe1954d9cda4c05b643dc0f26007a655c5/fastvideo_inference.json) |
| **第二波 E** | **Singularity V2 Ref2VA**、**Larry Turbo v4-600 EMA** | 设社区热门对照线：Singularity 先测 V2 常规权重的角色/运动与参考一致性，另测 `v2_pruned_int8` 作为低资源候选；Larry v4 先测作者建议的 6–8 步，对照 4 步快动作拖影。 | Singularity 有强使用信号，但主要改风格和动态；Larry 点赞多，但效果随动作和步数变化。各自按契约测，不混合 LoRA 或把风格偏好当加速。 |
| **参考档挑战者** | **LightX2V Ref2VA Turbo v1.0 768p 8 步 / v0.1 4 步；Pika Flex Turbo 4 步 Lite-R32；PAI PDD-8** | 用单参考图对现用 Omni，先择最有区分度的一个。原生 Ref2VA、普通 LoRA、PDD 头不能互换；Pika 4 步 Lite 不是原 Flex 6 步。 | 增加参考快档备选，但不能仅因模型 ID 多就多开服务。 |

**暂不承诺上架**：社区融合 ConvRot 列入少卡线的后续对照，须确认任务、血缘及量化路径；FlashGen 4 步（v1 仅 T2VA，v2 对应任务另核）、2 步实验、Spectrum 等近似缓存、新的 INT8 视频 VAE、W6A8 和 CUDA/Blackwell 专用格式不做默认路线。GGUF 的[使用信号很强](https://huggingface.co/unsloth/MiniMax-H3-GGUF)（3,784,914 计数），但它是权重包装/量化路线，不是一个新的质量模型；可在少卡线路验证了收益之后单开适配。不以接口存在或目前无法加载认定模型能跑或不能跑。

首批制品锁定见 [LightX2V 仓库 API](https://huggingface.co/api/models/lightx2v/Minimax-h3-Turbo?blobs=true) 和 [Pika 模型 manifest](https://huggingface.co/Pika-Labs/Pika-H3-Flex/tree/ca45d99f9b1d1859ffb9dc1cd6bfaaa994257f56)。后续 staging 要重新核对完整文件和已下载路径的 SHA；下列是公开 LFS 指针或 manifest 声明的 SHA-256，不是对本机缓存的验收：

| 制品（每行链接到锁定 revision） | SHA-256 |
| --- | --- |
| [LightX2V FL2VA 4 步 v1.0（Diffusers）](https://huggingface.co/lightx2v/Minimax-h3-Turbo/blob/ff0edf44b7a96e1b1b4a0c84287dfe9f6a7d133e/minimax_h3_fl2v_turbo_4step_v1.0_768p_bf16.safetensors) | `1bdabc2e9fce20b1db563b96bcf6e46adcad4c1964f423676436bf266cc7416c` |
| [LightX2V FL2VA 8 步 v1.2（Diffusers）](https://huggingface.co/lightx2v/Minimax-h3-Turbo/blob/ff0edf44b7a96e1b1b4a0c84287dfe9f6a7d133e/minimax_h3_fl2v_turbo_8step_v1.2_768p_bf16.safetensors) | `4c94278f9207209c193efd489e89c992d225e3fb3986c3658cf992c1e51f7b39` |
| [Pika Flex 原版 FL2VA](https://huggingface.co/Pika-Labs/Pika-H3-Flex/blob/ca45d99f9b1d1859ffb9dc1cd6bfaaa994257f56/fl2va/manifest.json) | `8ed6115d647ab11c1b38d04e63c4c6e1594128ae312f7b5635cd50563b7b9327` |
| [Pika Flex 原版 Ref2VA](https://huggingface.co/Pika-Labs/Pika-H3-Flex/blob/ca45d99f9b1d1859ffb9dc1cd6bfaaa994257f56/ref2va/manifest.json) | `eef684ba1258f0cdbbbda6128188ad2688417f2eb17ff875375e74a32b6d61b5` |

## 3. 并行分工与合并点

先定义共同试验输入、模型 ID、服务指标和发布清单，然后拆成不相互覆盖的开发任务。下表是**拟分配**，不是实例已启动或机器已领取。

| 分工 | 独立工作范围（拟） | 交付与依赖 |
| --- | --- | --- |
| Turbo agent | `artifacts/deploy/variants/lightx2v/` | A 的 4/8 步加载与采样；固定参考做相同 task；8 步 v1.2 的 AdaLN 单列数值回执。 |
| 少卡 agent | `artifacts/deploy/variants/hyperflow/` | B 的 6 步＋双时间条件；8 卡→4 卡逐 rank 显存、真实权重分片和无 CPU offload。只有单 4 卡稳定，才进双 4 卡并发。 |
| 音画 agent | `artifacts/deploy/variants/pika/` | C 的两个分区，各自的 manifest、renoise、角色和音频评测；先 FL2VA/T2VA 后 Ref2VA 多参考。 |
| 蒸馏整模 agent | `artifacts/deploy/variants/fastvideo/` | D 先做 VSA/参考语义的离线与单层验证；现网 FastH3 保持不动。若早期机时不足，该线后进机器验证。 |
| 社区画质 agent（第二波） | `artifacts/deploy/variants/community/` | E 的两条独立制品线，先对审定的参考／运动样本做成对对照，量化另开实验。 |
| 评测 agent + lead | `tests/video_variants/`、`docs/`；lead 独占公共 registry、网关与客户端 | 共享样本与评分、同卡数吞吐和可比较的回执。每个 agent 只改自己分支；代码可并行，合并入服务依赖各档通过质量和容量门。 |

目标仅为**真 910A 或经完整型号核实的无编号 910B**；各自锁定驱动/CANN/TBE 环境，不互换结论。机器按用途并行和分配，而非同一台上争用卡。实机阶段按 [AGENTS.md](../AGENTS.md) 在获准同代主机上做 live claim、专用端口/进程/缓存与 HCCL 域；dormant/CI 另确认。用户说有更多真 910A，启动前登记获准主机清单，不把已有生产实例当空闲。本轮无 claim、不启动任务。新实验不做运行时 CPU 权重 offload，不在 Mac 中转权重、激活或媒体；优先复用已核服务器缓存，新权重只走指定服务器。合并新 ID 前检查[上游模型许可](https://huggingface.co/MiniMaxAI/MiniMax-H3/blob/12253298adb81e36757eabebb81d2ba1c0cc70cc/LICENSE)与衍生物条件；对外服务另核服务及地域条款。

## 4. 验收：速度不是并发，能出片不等于好用

1. **先验实现与产物。** 钉死权重 SHA、实际 dtype、前向次数、音画 sigma/噪声、任务与实际输出尺寸/帧数、NPU 算子和 TP 分片；端到端 H.264 MP4、有应有的可解码立体声音轨，禁用无意 CPU fallback、运行时权重 offload 或沿用旧缓存的对照。出现黑帧、NaN、漏音、参考条件错配，先修复再测。对 LoRA/蒸馏按各自参考核算实现，再和原生 H3 做**产品**对照；不要求不同模型像素逐位相同，也不以 PSNR 自动替代音画验收。
2. **用同一批输入盲测。** 每个任务先 6 个短片冒烟：条件匹配、快动作/拖影、首尾帧锚点或角色一致性、中文/英文对白、环境音及音画同步；晋级者每任务至少 12 个代表场景 × 2 个固定种子，随机展示、两人独立评分，报告有效率、胜/平/负和失败类型。原生 T2VA/FL2VA 或现用 Omni 分别作为匹配任务对照；跨任务的总分不混排。[VBench / VBench-2.0](https://github.com/Vchitect/VBench)可另外评测可控性、视频一致性和物理，按它的协议单列，不把自动视频分数当音频分数；音频另看对白可辨、事件对齐和听感。具体质量门槛和主观取舍在第一轮盲评前与用户确认，不能事后移动门槛。
3. **测两类片长与分辨率。** 480 级先过请求 **5 s / 10 s**，报告实际 124/243 帧及像素；后验证 768 级。优先选择共同支持的 832×480 或 864×480、以及 1344×768；实际形状不同就分表。每个格子区分进程冷启动、首条（含形状编译）、热态无重复条件缓存，记至少 3 次热态供初筛；编码、DiT、VAE、封装、队列和下载分开。未测不填外推值。
4. **同卡预算验吞吐。** `1×8 卡` 对 `2×4 卡`（两组 HCCS 内独立副本）；若两卡通过才额外测四副本。每布局用同请求集跑并发 1/2/4，稳态固定窗口重复，晋级配置每格至少 40 个成功请求再报 P95，同时报所有提交/失败。报告**合格出片/小时、合格出片/卡时**、P50/P95（端到端和分离排队）、失败/OOM、各 rank 峰值 HBM，并用阶段重叠证明真正同时执行。不能把单进程收下两个 job 或仅限 5 秒低分辨率当成 10 秒高分辨率可并发。多服务器先用每卡时归一，再验证路由与排队，不暗中替换所选模型。

第一阶段的完成定义是：同代产物和质量通过、至少支持两种片长、同卡预算证明低延迟或高吞吐之一；其他指标保留实际数据。未达标的留在候选，不在 OpenDirector 宣称可用或复用外仓的 NVIDIA/带编号 910B 数字。
