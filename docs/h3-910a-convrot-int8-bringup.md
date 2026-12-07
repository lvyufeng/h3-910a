# 4090 同制品 INT8 ConvRot → 真 910A：首轮验收

[吞吐验收 #25](https://github.com/lvyufeng/h3-910a/issues/25#issuecomment-7472742655) · [部署主任务 #21](https://github.com/lvyufeng/h3-910a/issues/21) · [Project #10](https://github.com/users/lvyufeng/projects/10) · 2026-12-07 北京时间。

**保留：已经锁定 4090 线上同一份 DiT，并准备了首个 910A 整数累加的离线对照。** 尚未在 910A 构建或运行新核；不拿近似画质、FP16 回落、CPU 合成或外代昇腾证明通过。原生 TP、#11、Larry 和八个既有独立交付项不变。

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
2. **待授权，仅一次整数算子验证。** 建议 dormant `ts-58` (`ascend58`) 物理卡 0，40 分钟新租约、90 s 只读预检、一次私有构建/执行总预算 300 s + 10 s 终止宽限。此页不是授权或启动器。取得明确同意、开跑前已审核的 launcher 和 live `FREE` 租约后，再以本次登记和 BOOTTIME 交接证明剩余预算，核实真 910A、现有 Python/`site:compiler`/CANN 9.2.0 来源、真实编译目标、卡可见性和预置私有 launcher SHA；不修改目标机时钟、SoC 表或共享 SDK。没有可核 ABI/launcher 即停，不换机、不重新下载或编译环境。只有目标机私有目录可生成这两个诊断核的对象。
3. **通过条件。** 先检查实际 device ELF 与 MMAD/写回、参数顺序确为两个 I8 输入、两个有界未使用参数、I32 输出；不假定编译器保留未用形参。再判同步结果、两次各 512 个累加 I32 字全等与两枚奇数见证，无 FP16/BF16/CPU GEMM 或 residual/bias。原机保留对象 SHA、kernel/copy 命中、冷/重复墙钟、allocator、失败分类和退出清理结果。差一字或无法证明整数核就停，不按成片进度记分，不重启或重放不确定的尝试。
4. 仅整数诊断过门后，再规划**同一 SHA 的 QKV/FFN 单个真形状**对照，包括 4090/NPU 旋转、q、scale、整数输出和 epilogue；真实摄入的量化文件不能在控制机中继。之后同输入、同有效 NFE 比一条有声片，确认运动、首尾帧控制和语音，再做 `1/2/4/8` 副本的合格出片/小时及 P95。硬件/精度可行性不代表音画通过，端到端胜负也不由微型 GEMM 决定。

定向离线回归 **14/14**，既有视频评测契约 **230/230**。这些只检验参考、布局、拒绝错误输入和报表逻辑，不是 NPU 指标。

```bash
python3 -B -S -m unittest discover -s artifacts/deploy/variants/convrot -v
python3 -B -S -m artifacts.deploy.variants.convrot.tik_i8_micro --describe
```

本轮只读访问 `ts-133`，没有发生成请求、修改任何进程或占用新卡；没有编译、下载或传输本地环境、镜像、权重、激活或媒体。完整真 910A kernel、时延、峰值、copy/collective 和音画证据均未产生。
