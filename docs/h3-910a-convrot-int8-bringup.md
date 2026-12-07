# 4090 同制品 INT8 ConvRot → 真 910A：首轮验收

[同制品适配 #30](https://github.com/lvyufeng/h3-910a/issues/30) · [吞吐验收 #25](https://github.com/lvyufeng/h3-910a/issues/25#issuecomment-7472742655) · [部署主任务 #21](https://github.com/lvyufeng/h3-910a/issues/21) · [Project #10](https://github.com/users/lvyufeng/projects/10) · 2026-12-07 北京时间。

**已锁定 4090 线上同一份 DiT，并在真 910A 上验证了两种合成形状的原生 `INT8×INT8→INT32`：四次发射共 2,048 个累加结果逐字一致。** A01 发射前停止，A02 独立完成；这不是 H3 整层、成片质量或八卡吞吐验收。当前优先交付与硬门槛已固定为[逐层 offload 的八路单卡对 4090 八路单卡](<h3-910a-int8-dp8-parity.md>)。原生 TP、#11 和八个既有独立交付项不变。

## ts-133：权重身份和真实配方

- **同一字节文件。** 八个在跑的 SGLang worker 均指向 `/data/h3-int8/transformer.safetensors`。按同 inode、长度和时间戳的文件描述符在原机查了 **20,970,379,616 B**，完整 SHA-256 `e889202c41dafb67b10d67b97f0d8541508036a6090af23425a5c2615d03c47a`，与 [Comfy-Org 固定发布的 LFS 对象](https://huggingface.co/Comfy-Org/MiniMax-H3/blob/4b53a35191437de05370da548e59aeabe2a5a09a/diffusion_models/minimax_h3_fl2va_pruned_int8_convrot.safetensors) 相同。低 I/O/CPU 优先级、限速、受管理负载保护，原机 hash 墙钟 **193.635 s**，不是出片延迟；未返回权重。
- **200 个投影、组宽 256。** [脱敏回执](../artifacts/deploy/variants/convrot/ts133_baseline_20261207.json)记录 `int8_tensorwise` + ConvRot 的 200 个标记及 I8 矩阵、每输出通道 F32 scale。真实 `[N,K]`：QKV `[21504,5376]`、attention out `[5376,7168]`、FFN fc1 `[28672,5376]`、fc2 `[5376,14336]`，各 50 个。另有 F32 `[1025,8]` AdaLN 曲线表与 F16 输入宽度 8 的投影；不能只接 INT8 线性，然后把原生全量 AdaLN 当成这份制品。
- **运行配方。** SGLang `0.5.23`、Comfy Kitchen `0.2.42`、Torch `2.14.1+cu130`；每 worker 一卡、`fl2va`、DiT 永久常驻层参数 `10`、逐层 offload，文本编码器和 VAE 也配置 offload；`fa` 是注意力选项，不是线性投影的后端证明。两个已有启动日志分别确认 200 个 serialized layers 都选 `comfy_kitchen`、JIT 0；已对照安装源码的 `torch.ops.comfy_kitchen.int8_linear` 分支。这是**加载/调度证据**，不是新 CUDA kernel trace 或全部八路负载测量。
- **不是假定的 8 步 Turbo。** 已有 `800×448 / 107 帧 / 24 fps` 样本的 `MiniMaxH3DenoisingStage` 内完成 `50/50`；已安装源码与 [v0.5.23 的进度写法](https://github.com/sgl-project/sglang/blob/v0.5.23/python/sglang/multimodal_gen/runtime/pipelines_core/stages/model_specific_stages/minimax_h3/stages/denoising.py#L824-L863) 和 [循环](https://github.com/sgl-project/sglang/blob/v0.5.23/python/sglang/multimodal_gen/runtime/pipelines_core/stages/model_specific_stages/minimax_h3/denoise_loop.py#L529-L599) SHA 一致：sigma 边界数减一，每次 loop 调一次模型入口。日志不能替代实际模型内核计数、每请求缓存/跳步证明、独立并发请求数或把该样本硬绑到过往的 150 s 请求。默认音画 shift 12/3；下一次配对冻结实际步表而非只抄默认。
- **只覆盖 DiT。** worker CLI 没显式替换 encoder、双 VAE 或 LoRA；原模型树中见 Qwen3-VL 14 片（66,714,912,872 B）、视频 VAE 配置、音频 VAE 605,429,308 B/32 kHz。有关配置 Git blob 与[历史官方 FL2VA 回执](../artifacts/diagnostics/round122/checkpoint_verified122.json)匹配，但本轮未重读其完整 tensor payload、动态 LoRA/模型 cache 状态或实际执行 dtype。不能以旧 `ts-217` 大小清单代替真 910A 这个制品的 SHA 验证；它不是目标卡。

## 已定位：拦点在旧代融合接口，整数 Cube 值得单独核验

| 层级 | 可核证据与边界 |
| --- | --- |
| 原样调用 Comfy Kitchen 昇腾后端 | [固定源码](https://github.com/Comfy-Org/comfy-kitchen/blob/08ef2216d097fb33cbcf0287a9413dd3167de675/comfy_kitchen/backends/ascend/__init__.py#L467-L531)即使不走 `npu_rotate_quant`，仍需要 `npu_quant_matmul`。[post7 对应 Torch-NPU 路由](https://github.com/Ascend/op-plugin/blob/79a42714ebf7662b5a3f7361f2b86ebb3dc4a1e3/op_plugin/ops/opapi/QuantMatmulKernelNpuOpApi.cpp#L334-L366)落到 V5/WeightNz。CANN 9.2.0 [RotateQuant](https://gitcode.com/cann/ops-nn/blob/9.2.0/matmul/rotate_quant/docs/aclnnRotateQuant.md#L19-L24)、[QuantMatmulV5](https://gitcode.com/cann/ops-nn/blob/9.2.0/matmul/quant_batch_matmul_v4/docs/aclnnQuantMatmulV5.md#L22-L24) 与 [WeightNz](https://gitcode.com/cann/ops-nn/blob/9.2.0/matmul/quant_batch_matmul_v3/docs/aclnnQuantMatmulWeightNz.md#L20-L22)的支持表均排除 Atlas 训练旧代；不要运行已知不支持的路径当主方案。符号可见或改输出 dtype 不构成支持。 |
| 拆分旋转与激活量化 | [aclnnDynamicQuant 支持表](https://gitcode.com/cann/ops-nn/blob/9.2.0/quant/dynamic_quant/docs/aclnnDynamicQuant.md#L19-L28)旧代只支持特定 FP16 对称逐行量化，不等于现有 Python 调用在本机、实际形状已过。[同代旧 Omni 报错](vllm_omni_910a.md#L145-L150)也不能否定所有 FP16 路径。只在整数核过门后，锁住同一 group 256 regular Hadamard、已旋转的 I8 权重/scale、激活行量化和输出舍入；对照 4090 **实际后端**的中间结果，不用 CPU 合成取代 CUDA。 |
| 拆分整数累加 | [归档 TIK 能力表](../artifacts/diagnostics/round82/gemm/sdk/te_platform_cce_params.py#L917-L929)有 `s8s8s32`，[C0 布局](../artifacts/diagnostics/round82/gemm/sdk/matmul.py#L324-L347)说明 signed I8 C0=32。仅为候选依据。已执行的[同代 R82](../artifacts/diagnostics/round82/gemm/runtime06/probe_fp32_out.json#L45-L88)是无后缀 `910B` 上的 **FP16×FP16→FP32**。我们借其[两段写回](../artifacts/diagnostics/round82/gemm/tik_gemm_legacy5_82.py#L35-L49)和五 GM 参数布局；不同目标/编译路线的[直写失败](../artifacts/diagnostics/round363/RESULTS.md#L5-L13)不能泛化，[后续构建修正](../artifacts/diagnostics/round366/BREAKTHROUGH.md#L62-L89)也不能证明 INT32 写回正确。 |

## 离线交付与第一道真机门

1. [标量 oracle](../artifacts/deploy/variants/convrot/quant_oracle.py#L48-L124)在 `M=8,K=256,N=32` 用 Python 精确整数累加，独立检查 FP32 每行/每输出通道 scale 与小端 FP16 字；[旋转/量化助手](../artifacts/deploy/variants/convrot/quant_oracle.py#L132-L208)采用合成舍入规则，不是生产契约。[TIK emitter](../artifacts/deploy/variants/convrot/tik_i8_micro.py)只描述固定 `16×256×32` 和 `16×2048×32` 的 I8→I32 核及打包/回读比较，**没有 BuildCCE、SDK 导入或执行入口**。后一形状有 `±33,032,065` 两个奇数见证；若 INT32 中途经浮点单精度，至少会出现字差。`--describe` 只返回形状与合成摘要。
2. **执行边界。** 按 [2026-12-07 常设授权](https://github.com/lvyufeng/h3-910a/issues/30#issuecomment-7476045052)，仅同一 `ts-58`（`ascend58`，dormant）物理卡 0、同一对合成整数形状无需逐次询问。仍需新实验 ID、GitHub 登记、40 分钟 live `FREE` 租约、90 s 只读预检和 BOOTTIME 交接；私有构建/执行限一次 300 s + 10 s 终止宽限。核实真 910A、预置 Python/`site:compiler`/CANN 9.2.0、卡可见性及 [五 GM 启动器](../runtime/run_convrot_i8_micro.sh)所复用的 bridge SHA。不改时钟、SoC 表或共享 SDK，不换机、不下载环境，不重放不确定的尝试。这个授权不含其他主机或卡、真实权重、整模、并发、现网及精度变更。
3. **通过条件。** 先检查实际 device ELF 与 MMAD/写回、参数顺序确为两个 I8 输入、两个有界未使用参数、I32 输出；不假定编译器保留未用形参。再判同步结果、两次各 512 个累加 I32 字全等与两枚奇数见证，无 FP16/BF16/CPU GEMM 或 residual/bias。原机保留对象 SHA、kernel/copy 命中、冷/重复墙钟、allocator、失败分类和退出清理结果。差一字或无法证明整数核就停，不按成片进度记分，不重启或重放不确定的尝试。
4. 仅整数诊断过门后，再规划**同一 SHA 的 QKV/FFN 单个真形状**对照，包括 4090/NPU 旋转、q、scale、整数输出和 epilogue；真实摄入的量化文件不能在控制机中继。之后同输入、同有效 NFE 比一条有声片，确认运动、首尾帧控制和语音，再做 `1/2/4/8` 副本的合格出片/小时及 P95。硬件/精度可行性不代表音画通过，端到端胜负也不由微型 GEMM 决定。

## A01：编译调用返回，发射前停在产物读取

[授权与登记](https://github.com/lvyufeng/h3-910a/issues/30#issuecomment-7475170820) · [实跑提交 `2416481`](https://github.com/lvyufeng/h3-910a/commit/24164813bef342908224aa24fd9ae87b886c14b3) · [脱敏现场回执](../artifacts/deploy/variants/convrot/ts58_i820261207a01.json)。

| 核验项 | A01 结果 |
| --- | --- |
| 卡和工具链 | 实机 `ts-58` 8 张真 910A 均健康空闲；只暴露物理卡 0。原机 Torch `2.10.0+cpu`／Torch-NPU `2.10.0.post7`，实际 TBE 目标 `Ascend910A`／`dav-c100`，`tik.matmul(s8s8s32)` 能力查询为 `true`。能力查询不等于核发射。 |
| `16×256×32` | TIK 发射器到 `BuildCCE` 的墙钟 **0.265 s**。从执行源码和 `nonprivate_input` 报错位置可知 `BuildCCE` 已返回，诊断器在打开构建的对象或元数据后，因属主／权限门禁停止，未核出具体文件及其 mode，未取得设备 ELF／ABI 或候选对象 SHA。不是 CANN 的 INT8 算术拒绝。 |
| `16×2048×32` 和比较 | 未进入 K=2048。两个形状共 **0 次候选核发射、0 个实机 INT32 对照字**，无实机精度、kernel/copy 时间、显存峰值、同卡/多卡基准或样片。 |
| 进程和租约 | 包装器退出 1、未超时，原机记录整数秒 **29 s**；探针 **25.093 s**，均非算子时延。入场保守余量 **2,343.348 s**。HF32（matmul 关、conv 开）和 JIT（开）均复位并读回；0 个本实验进程、私有 socket/FIFO、活动 Unix socket 和设备计算进程。共享租约已释放并回读，A01 不重放。 |

[离线修正](../artifacts/deploy/variants/convrot/run_i8_micro.py#L79-L121)只给**新生成的**对象／JSON／CCE 使用有界读取：固定 `0700`、同一属主的根，逐级拒绝符号链接、跨文件系统及组／他人可写路径；文件须同属主、单硬链接、常规文件，读前后 inode/大小/时间戳稳定。因此允许根内 `0644` 的编译产物；源码和交接仍独立要求 `0600`，五槽签名、设备指令和 I32 逐字门槛仍在。`0644` 是回归用例，不是 A01 实测文件权限。定向离线 **47/47**、既有视频评测 **230/230**，包含合成 CCE 验证通过／拒绝错误输出 dtype；未在卡上复验修正。

**A01 事后只读查实。** [静态回执](../artifacts/deploy/variants/convrot/ts58_a01_static_readback.json)表明 `.o`、`.json`、`.cce` 都是执行用户持有的 `0640`，且在 `0700` 根内；原 A01 首次读取的是 `.o`，因此是诊断器的权限规则拒绝，不是 SDK 构建失败。留存对象是 `elf64-hiipu` 的 `ET_EXEC`，sidecar SHA 匹配；真实设备入口的 `.text` 范围 448 B，包含两条 `MMAD.s8`、一条 `MOV_L0C32_TO_UB` 和一条 `MOV_UB_TO_OUT`。生成 CCE 明确为两个精确 I8 输入、两个未使用的辅助指针，最后一个为 I32 输出。只读核验期间没有初始化 NPU、注册或发射内核。

## A02：真 910A 的两块合成整数核均逐字通过

[执行登记](https://github.com/lvyufeng/h3-910a/issues/30#issuecomment-7476893621) · [实跑提交 `84aea77`](https://github.com/lvyufeng/h3-910a/commit/84aea77f3ef2b6edcd27c362c28bcf6792659909) · [脱敏回执](<../artifacts/deploy/variants/convrot/ts58_i820261207a02.json#L1-L63>)。

`ts-58` 物理卡 0 独立构建两种形状。按 ELF 符号表定位唯一设备入口，而不是猜反汇编标签；检查五个 GM 参数的签名、`MMAD.s8` 和完整 I32 写回链。反汇编和注册使用同一份封印字节。每次发射前核实 512 个输出位置均是本次哨兵；发射后同步并回读。两块核的输入、辅助缓冲区均保持原字节。

| 形状 M×K×N | 发射和验算 | 发射＋同步墙钟：第一次／同进程重复 | 进程 allocator 峰值：已分配／保留 |
| --- | --- | --- | --- |
| `16×256×32` | 2 次，1,024 个 I32 字，0 字差 | 0.311／0.066 ms | 17,408／2,097,152 B |
| `16×2048×32` | 2 次，1,024 个 I32 字，0 字差；两次均保留 `+33,032,065`、`−33,032,065` | 0.179／0.067 ms | 103,424／2,097,152 B |

这两个奇数不能被 FP32 精确表示；实际结果排除了该见证在写回时经 FP32 取整。每块入口静态分别有 2／3 条 `MMAD.s8`，并各有一条 `MOV_L0C32_TO_UB` 和一条 `MOV_UB_TO_OUT`；这里是反汇编行数，不是 profiler 的动态计数。每块四个 I8 缓冲的 H2D 合计 12,352／98,368 B，发射前后均单独回读。上表墙钟不含这些拷贝，也不是独立冷启动、P95、整层用时或整机 HBM。零 collective。

包装器退出 0（34 s，整数秒记录），探针 25.230 s；HF32/JIT 状态均已恢复。原机确认 8 卡健康空闲、无本实验进程或 IPC，40 分钟租约已提前释放并回读。未加载 H3 权重、启动服务、出片或测试并发，也没有本地编译或环境/镜像下载。离线回归 50/50、既有视频评测 230/230。

**结论：** 保留这两种形状的原生有符号整数乘加路径，不将其计为 H3 部署已通过。下一道不同范围的门是同一 SHA 的一个真实 QKV／FFN 投影：与 4090 对照分组旋转、逐行激活量化、整数累加和乘回 scale 后的输出。在此之前，不能判断整模音画是否保真，或 910A 是否也以八路单卡 offload 胜过并行。

```bash
python3 -B -S -m unittest discover -s artifacts/deploy/variants/convrot -v
python3 -B -S -m artifacts.deploy.variants.convrot.tik_i8_micro --describe
```

阶段 0 原机只读 `ts-133`。A01 仅在隔离远端尝试两个固定合成核中的第一个，未起服务、未发生成请求、未改共享工具链或原生 TP，未在本地编译或下载环境/镜像，未中继任何权重、激活、媒体、设备对象或原始日志。
