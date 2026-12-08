# 同款 H3 INT8：910A 八路单卡对 4090 八路单卡

[交付 #30](https://github.com/lvyufeng/h3-910a/issues/30) · [配对验收登记 #25](https://github.com/lvyufeng/h3-910a/issues/25#issuecomment-7478190374) · [部署主任务 #21](https://github.com/lvyufeng/h3-910a/issues/21)

**交付目标是服务八个不同请求，不是加速一个请求。** 每张真 910A 只为自己的单卡进程执行一条完整的 FL2VA 生成链；8 个进程互不依赖。最终以 8×910A 对 `ts-133` 的 8×4090 实测，合格有声片/小时不能低、请求 P95 不能高，音画与可靠性也不能退步。**目前没有这组端到端配对结果。**

## 部署与调优顺序

| 项目 | 目标配置与证据 |
| --- | --- |
| 同一模型 | 使用 [4090 原机核过全 SHA 的 ConvRot DiT](<../artifacts/deploy/variants/convrot/ts133_baseline_20261207.json#L22-L43>)：`e889202c41dafb67b10d67b97f0d8541508036a6090af23425a5c2615d03c47a`，50 个 block、200 个已量化投影。沿用已旋转的 I8 权重与原 scale；不重复旋转、不重新量化、不替换为快步模型。实际 text encoder、视频/音频 VAE 的制品、运行 dtype 和 sampler 也要对账；不能只凭同一 DiT 宣称整模相同。 |
| 每卡一个 worker | 8 个不同物理设备各绑定一个独立 worker；每个请求的编码、DiT 和双 VAE 都在其自己的卡上计算，不引入跨卡 TP/USP/HCCL，也不共享别卡的编码器或 VAE。CPU 可以储存权重、调度、封装媒体，不能替 INT8 投影做 GEMM。另有原生 TP 基线，不改其服务和精度约束。 |
| 逐层 offload | 从 [4090 的实测启动配置](<../artifacts/deploy/variants/convrot/ts133_baseline_20261207.json#L7-L21>) 起步：DiT 常驻层数 **10**，其余按层从 host 读入；编码器、VAE 也 offload，各预取 1。核对实际常驻层、各阶段显存峰值和传输，不能只看启动参数。只读权重优先共享文件映射；每个 worker 自己持有可写缓冲与 stream/event。用有限 pinned 缓冲预取下一层，前一层计算结束后才复用；不要求把未变权重反向写回 CPU。 |
| 单卡到八卡 | 先在获准机器验证真实 QKV/FFN 投影（旋转、动态量化、I32 累加、scale/输出），再用一张卡完成含音频的同输入样片。然后逐次放到 2、4、8 路：固定其他设置，观察单卡与全机的 H2D 有效带宽、拷贝等待/重叠、NUMA 内存、每卡 HBM 与最长请求。若饱和，先调整 NUMA 放置、预取深度与常驻层数；不减 NFE、不降音画规格。调过的配置单列，冻结后再验收。 |

**为什么要测主机带宽：** 按同一回执中的四种 `[N,K]` 形状计算，每个 block 的四个 I8 矩阵共 `385,351,680 B`。若每次全层遍历从 CPU 重载 40 个非永久常驻 block 各一次，单路仅这四种矩阵就需 `15,414,067,200 B`（14.36 GiB）；八路各遍历一次合计 `123,312,537,600 B`。这是给定策略下的搬运量估算，不是已测 H2D，更不是要求同步搬八份；不含 scales、其他参数、编码器或 VAE。不同常驻策略、设备端复用与真实带宽必须实测。取得 4090 的配对吞吐 `R`（整机合格片/小时）和每片实际全层遍历数 `F` 后，同一策略仅这部分的平均传输需求就是 `R × F × 15,414,067,200 / 3600` B/s；`R` 已含八路，不再乘八。可先与 910A 八路实测可用带宽比较，区分搬运瓶颈与计算瓶颈。

**主机内存也要算。** 若八个进程各私有复制一整份 DiT 和文本编码器分片，仅这两类文件的字节数就是 `8 × (20,970,379,616 + 66,714,912,872) = 701,482,339,904 B`（653.31 GiB），还没计入双 VAE、预取缓冲和临时激活。这不是实际 RSS，也不是硬性容量下限。先查只读映射是否真正共享，逐进程看 PSS、全机看可用内存和 pinned 峰值，避免把共享页重复累加，或把 1 路成功误当成 8 路不会 OOM。

**首个真投影。** 从一个 QKV 权重 `[N,K]=[21504,5376]` 开始。只用 A02 的 `M=16,N=32,K=256` 微核铺满时，16 行就会有 `(21504/32)×(5376/256)=14,112` 个子块；如果逐块从主机发射，还要合并跨 K 累加。这不是部署方案。应把分块与 I32 累加放进设备内，按完整输入行量化，在完整 K 求和后再乘回 scale。先同输入逐站对照 4090（旋转输出、激活 I8/行 scale、I32 累加、最终输出），再按服务实际 token 数和多请求负载计时；不能用 16 行测量推算整层时延。

### QKV 整数段：真机合成数值已通过

[源码登记](https://github.com/lvyufeng/h3-910a/issues/30#issuecomment-7480791086) · [真机回执](<../artifacts/deploy/variants/convrot/ts58_qkv20261208b05.json>) · [固定形状 TIK 候选](<../artifacts/deploy/variants/convrot/qkv_i8_slab.py>) · [完整合成参考](<../artifacts/deploy/variants/convrot/qkv_i8_fixture.py>)。

- 真 910A（`ts-58` 物理卡 0）编译并运行了 `[M,K,N]=[16,5376,21504]` 的完整 QKV 整数段：`blockDim=24`，ACL 报 32 核，L1=1 MiB、L0C=256 KiB、UB=256 KiB，构建 0.76 s，ELF 文本 1,220 B，内核符号唯一且从封印字节注册。**两次发射各回读 344,064 个 I32 字，全部与独立参考逐字相同**（差异 0、SHA-256 均为 `46a965…876b`），两枚不同哨兵（`±2²⁹`）都被完全覆盖（剩余 0 字），签名见证 `±86,709,377` 成立，输入前后逐字节不变。
- 在内核符号覆盖的反汇编地址范围内，静态计数为 `MMAD.S8:12`、`LOAD_L1_TO_L0A/B_2D.B8:12/11`，有完整的写回指令。按地址读取的标记为 `DMMMMMMMMMMMMWD`；它不证明运行时每个面板的指令顺序。是否写对仍由两次完整回读判定，而不是由指令行数判定。A02 的单组判据保持不变。
- B05 只覆盖合成输入、单卡、一个 16 行片段；不含整层 DiT、逐层 offload、完整音画或 8 路并发。B01/B02 在建实验目录前退出，B03/B04 完成编译但在内核注册前退出。B05 成功发射两次。静态操作码行数不是运行时指令计数。

### 真实权重：block 0 的 I32 对照

[直传与落盘校验](<../artifacts/deploy/variants/convrot/ts58_qkv20261208b08_weights_transfer.json>)完成后，[只读审计](<../artifacts/deploy/variants/convrot/ts58_realqkv_block0_audit_20261208.json>)冻结了 block 0 的 QKV 权重、每输出通道的 scale 和一份确定性测试激活。CPU 用有符号整数为这组输入计算了独立的 `[16,21504]` 参考，逻辑行序摘要为 `897ca992d6c425498bb32b75cc252d62afca2f93d3226585a5dc980521b16412`。CPU 参考不参与设备推理。

**C01 已通过真实权重的整数段。** [真机数值与清理回执](<../artifacts/deploy/variants/convrot/ts58_realqkv20261208c01.json>) · [一次性源码登记](<https://github.com/lvyufeng/h3-910a/issues/30#issuecomment-7509525073>)。`ts-58` 物理卡 0 用同一 B05 对象（没有重编译）计算真实的 `[21504,5376]` I8 权重 × 16 行测试激活。两次发射各 **344,064** 个 I32 字，与独立参考逐字比较共 **688,128/688,128 相同**；最大绝对差 0。每轮发射前分别读回并确认填满 `+2²⁹` / `−2²⁹`，发射后哨兵残留均为 0，行 0 首/末通道均为 `138414` / `180631`。scale 只核验身份，没有乘回输出。

| C01 单卡实测 | 范围 |
| --- | --- |
| 0.463 ms / 0.240 ms | 同一进程中第一次 / 第二次主机发射＋流同步；不含 H2D 或结果回读，不是内核事件时间、冷启动或整层延迟。 |
| 115,691,584 B / 8.206 ms | 四个已打包输入的 H2D 阶段墙钟（含建张量、输出分配及同步）。发射前后各把输入完整读回一次，均与主机字节一致。一次搬运不代表八路可维持的带宽。 |
| 117,528,576 B / 119,537,664 B | 该段 Torch NPU 分配 / 保留峰值，不是整模显存。零集合通信；探针 35.079 s，包装器 45 s；进程数学开关恢复，8 张卡健康空闲、无实验进程或 IPC，租约已释放。 |

本轮保留的是这一个真实权重张量的整数计算，不是整层或生产精度批准。没有运行原生 4090 激活、应用 scale/bias、执行整模前向、生成音画或压测任何服务。

**为什么还要做 CUDA 对照。** [Comfy Kitchen v0.2.42 的 CUDA Python 适配器](<https://github.com/Comfy-Org/comfy-kitchen/blob/6022b48b7e39fdd31f0124de268a8267af46d4e0/comfy_kitchen/backends/cuda/__init__.py#L2151-L2195>)的完整 SHA-256 `d4cb1f92…9909` 与 [ts-133 已安装文件的冻结摘要](<../artifacts/deploy/variants/convrot/ts133_baseline_20261207.json#L44-L56>)一致。它在非单行路径上可选[融合旋转量化或分步量化](<https://github.com/Comfy-Org/comfy-kitchen/blob/6022b48b7e39fdd31f0124de268a8267af46d4e0/comfy_kitchen/backends/cuda/__init__.py#L2269-L2297>)，矩阵乘和缩放也有 [CUTLASS 与 cuBLAS 两种路径](<https://github.com/Comfy-Org/comfy-kitchen/blob/6022b48b7e39fdd31f0124de268a8267af46d4e0/comfy_kitchen/backends/cuda/__init__.py#L2358-L2436>)。发布的 [CUDA 旋转量化源码](<https://github.com/Comfy-Org/comfy-kitchen/blob/6022b48b7e39fdd31f0124de268a8267af46d4e0/comfy_kitchen/backends/cuda/ops/int8_linear.cu#L273-L306>)含 FP32 有序加法、四段 stride 1/4/16/64 的 FHT、`1e-30f` 的 scale 下限与 `[-128,127]` 钳位；适配器文件相同不证明某次请求选中了哪条已编译 CUDA 路径。

**已把这个契约逐字建模。** [模拟器](<../artifacts/deploy/variants/convrot/ck_activation_contract.py>)按源码的运算顺序实现：FP32 逐位正确的 `((a+b)+c)-d` 四段 FHT、行 absmax、`fmaxf(min(absmax, bf16max)*(1/127), 1e-30f)`、bf16 值/scale 各一次 RNE、`nearbyintf` 与 `[-128,127]`；除法用精确有理数取整以避免双重舍入。[对照回执](<../artifacts/deploy/variants/convrot/ck_activation_contract_20261208.json>)在同一 16 行输入上测量：

| 与 C01 诊断契约比较 | 结果 |
| --- | --- |
| 变换保真度 | 336 个 group 上，模拟四段 FP32 FHT 与精确有理数 Hadamard 的最大绝对差 `2.906e-07`（相对行幅 `3.08e-07`），说明仿真的是同一变换而非另一个矩阵。 |
| bf16 激活（线上静态默认） | 86,016 个 I8 输入中有 **16,786 个（19.5%）** 相差恰好 1 步；行 0 的 scale 由 `0.00790553` 变为 bf16 的 `0.00793457`。 |
| float 激活（对照） | 仅 **1/86,016** 个相差 1 步——说明差异主要来自 bf16 往返，而不是 FHT 的 FP32 舍入。 |

因此：**C01 的 I32 摘要不能直接当作 4090 的整数输入**。下一步必须先决定并实测 4090 该层实际的激活 dtype，再在 910A 侧实现同一契约（bf16 值/scale + `[-128,127]` + `1e-30` 下限），用同一份浮点字节逐站对照；这一项仍是离线契约，不含 GPU 运行或计时。

**累加之后的浮点段也建模了。** [CUTLASS 反量化尾声的公开源码](https://github.com/Comfy-Org/comfy-kitchen/blob/6022b48b7e39fdd31f0124de268a8267af46d4e0/comfy_kitchen/backends/cuda/ops/cutlass_gemm_int8.cu#L60-L120)以显式 EVT 链给出契约：`D[m,n] = (Σ A·B) · x_scale[m] · w_scale[n] + bias[n]`，`ElementAcc=int32_t`、`ElementCompute=float`，bias 以**输出 dtype** 读入，最后只转换一次。[模拟器](<../artifacts/deploy/variants/convrot/ck_epilogue_contract.py>)按发布顺序实现两步 binary32 乘法、输出 dtype 的 bias 与一次 RNE 转换；[回执](<../artifacts/deploy/variants/convrot/ck_epilogue_contract_20261208.json>)由 C01 审计复算。

- 该形状在 Ada（算力 8.9）上走 CUTLASS 尾声：Turing 分支只匹配 (7,5)，cuBLAS 偏好函数恒为 false，CUTLASS 需 major ≥ 8 且扩展已编译、环境开关未关。这三项是**未观测的依赖**，不能当作已证实。
- 适用范围可核：C01 参考的最坏 `|acc| = 1,141,776 < 2²⁴`，故 I32→F32 精确、末尾只有一次 bf16 舍入。block 0 QKV 的已审计张量对只有权重与 scale，没有 bias；其他投影未审计。cuBLAS 回落路径（INT32 GEMM + 独立反量化）有各自的舍入顺序，**未建模**。

**两段契约合龙与逐站清单。** [合龙模型](<../artifacts/deploy/variants/convrot/ck_projection_model.py>)把「激活契约 → I8/行 scale → INT8×INT8→I32 → CUTLASS 尾声 → 输出 dtype」串成一条，并冻结成五站清单：`float_input`、`activation_i8`、`activation_row_scale`、`accumulator_i32`、`output`。[回执](<../artifacts/deploy/variants/convrot/ck_projection_model_20261208.json>)用 256 宽合成用例给出两条结论：

| 合龙检查 | 结果 |
| --- | --- |
| 同一契约自比 | 五站全同（`all_stations_equal: true`），模型自洽。 |
| 同浮点输入、仅换激活契约 | `float_input` 相同；I8 512 个输入中 166 个不同、I32 16 个累加器中 16 个不同（最大差 1,760）。**契约不一致时两端数值对照无意义**。 |
| 清单守卫 | 契约、dtype、形状、站集合任一不符即拒绝比较（`activation_contracts_differ` 等固定码），不会把不可比的回执算成“差异”。 |

这就是后续真机配对采集的载体：两侧各填五站摘要，先验契约与输入一致，再逐站判等；任何一站不等都能定位到具体阶段，而不是只给一个端到端结论。

**C02 执行器已准备好，但未领卡。** [run_ckquant.py](<artifacts/deploy/variants/convrot/run_ckquant.py>) 与 [外壳](<runtime/run_convrot_ckquant.sh>) 按 C01 同一隔离模式实现：只读真实 block-0 I8 权重与 F32 scale，用 CK 契约把冻结浮点行量化成 I8/行 scale，喂给**已核验的同一个 B05 内核对象**（不重编译），两轮双哨兵逐字核对设备 I32，再在主机按 CUTLASS 尾声契约得到 bf16 输出并冻结五站。`--describe` 与 `--help` 已在本地验证；18 项离线测试覆盖来源复用、站形状、清单可被比较器消费、拒绝路径与“无编译符号”。对账打包器 [summarize_ckquant.py](<artifacts/deploy/variants/convrot/summarize_ckquant.py>) 与离线门禁用例已就绪：它只读取本地已过滤回执，逐项核对释放、清理、两次哨兵、B05 身份、五站清单与恒定截止，任何一项不符即拒（14 项变异用例）。范围登记见 [#30 C02 范围](https://github.com/lvyufeng/h3-910a/issues/30#issuecomment-7511530583)，其中明确写明本条不构成资源授权。控制器已离线备好：`/tmp/h3-ckquant-c02-controller.py`（37,148 B，SHA-256 `481d5185e5d3f41a819e96edb9a2ce8861142e57629c15b194aa0ab782998a29`），沿用 C01 的三参数授权模型（REV、范围评论、execute-once 评论）、40 分钟租约、90 秒只读预检、30 秒绝对交接与一次调用，并按 C02 语义校验十二个暂存源、五站清单与输出绑定；静态自检 93 项（含 97 个收据变异全部被拒）与本地实测拒绝路径均通过。只读审计器也已扩展以保留 C02 字段（提交 `1db8bdf`，`ts58_host_audit.py` SHA-256 `50e6df8b5e3a1f8ccf73528e38a8b44cae1c32b421031c6d1321b9c31a5e5579`）。当前状态仍是“可执行、无授权、无租约”：仓库里没有 C02 的 execute-once 评论，也不存在 C02 状态目录或租约。

## 怎样才算“至少追平”

逐档成对测同一发布制品、输入和参考图 SHA、种子、步表、实际 NFE、几何/音轨、缓存状态、请求到达模式及重试策略。首个主测档取 [已见于 4090 日志的 `800×448 / 107f / 24 fps`](<../artifacts/deploy/variants/convrot/ts133_baseline_20261207.json#L59-L69>)，双声道 32 kHz；如测其他规格须另列。历史日志的 `50/50` 不等于新请求的实际 NFE；旧约 150 秒不是当前基线。冷启动/首次编译、热态无参考缓存与命中缓存分开；不拼接两侧不同批次的最好结果。

| 最终 8 对 8 指标 | 硬门槛 |
| --- | --- |
| 合格有声片/小时 | **910A ÷ 4090 ≥ 1.00**。同一完整测量窗口取首个提交至最后一个终态（包括失败、超时、不合格尾部）；分子只数不同逻辑请求的合格成片，重复 POST/重试不能多算。按固定 8 卡同时报告每卡小时。 |
| 端到端 P95 | **910A ÷ 4090 ≤ 1.00**。同一负载档每侧至少 40 条可取完整有声片，含排队、编码、去噪、双 VAE 和 mux；不能只取通过盲评的快片。固定相同计时边界，不混用单步/去噪计时和下载耗时。失败不能当作零耗时，也不能通过丢弃慢请求换 P95。 |
| 真八路与可靠性 | 必须能在同一时间段从八张不同物理卡观察到八个独立请求实际执行，不能用端口就绪、同时提交、排队跨度或卡的标称数量替代。相同任务清单下失败/OOM/不合格片不得更多；无自动降级或无记录重发。 |
| 音画不降 | H.264/有声 MP4 可完整解码，分辨率、帧率/帧数、双声道、采样率和音画时长一致；另做固定输入、隐藏平台的首尾帧控制、运动、画面伪影、声音及同步对照。只验有音轨不是质量通过；未经接受的精度变化不晋升。 |

**采证方式。** 两边使用同一份预先封存的请求清单（逻辑请求 ID、输入/参考/seed 指纹、计划到达时间与容许抖动）。每边用本机单调时钟记录提交、绑定的 worker/物理卡、实际模型执行区间，以及 MP4 可取或失败的终态；跨机只比较各自时差，不相减两机挂钟。逐请求关联实际步表/NFE、可解码成片和盲评回执。开跑前先确认采集器能把一条提交追踪到完整有声片；遥测缺失不补估。压测只在单独获准的资源与窗口开展，现有 4090 服务不因本方案被重启或加压。

任一性能线没达到，不能用另一项超出来抵消。基线缺失、样本不足或证据不配对时写“未验证”，不是“持平”。计分与质量确认、实机来源审核和生产批准分开。本路线允许逐层 offload，不改[其他版本要求的全驻留验收](<../tests/video_variants/README.md#L139-L155>)。

[A02](<../artifacts/deploy/variants/convrot/ts58_i820261207a02.json#L8-L24>) 是两个小形状的合成参考，[B05](<../artifacts/deploy/variants/convrot/ts58_qkv20261208b05.json#L158-L195>) 是完整 QKV 宽度的合成参考，[C01](<../artifacts/deploy/variants/convrot/ts58_realqkv20261208c01.json#L115-L156>) 才使用真实的 block 0 权重。三者均不是整投影浮点输出、完整有声片或八路性能结论。修改目标不授权给线上 4090 加压力；真机作业另核范围和有效租约。

**八路带宽需求模型（不是实测，也不是结论）。** [capacity_model.py](<artifacts/deploy/variants/convrot/capacity_model.py>) 只用已审计的 4090 基线回执推导 910A 必须达到的搬运条件：[回执](<artifacts/deploy/variants/convrot/capacity_requirements_20261208.json>)。

| 量 | 值 | 来源 |
| --- | --- | --- |
| I8 投影权重 | 200 份、每份 96,337,920 B | 回执 `payload_bytes_by_dtype.I8` ÷ 200 |
| 单 block 量化权重 | 385,351,680 B | 4 份/block |
| 每 forward 流式搬运（下界） | 15,414,067,200 B（40 block） | 10 常驻 + 40 流式 |
| 每 forward 流式搬运（上界） | 17,116,767,392 B | 余下非量化载荷全计入 |
| 每 clip 流式搬运 | 770.7 GB（下界） | 50 个 forward |

由此得到的**要求**（不是性能）：若 4090 同负载实测为 `T` 秒/片，910A 全暴露串行搬运所需带宽为 `770.7/T` GB/s（下界）。在 8/12/16/20/25 GB/s 下，裸露搬运时间为 96.3/64.2/48.2/38.5/30.8 秒每片（下界）。所以这条路径**对 910A 的 H2D 持续带宽极其敏感**：这也解释了为什么下一步真机必须先量到四个事实——逐卡持续 H2D 带宽、生产 token 形状下的 INT8 吞吐、4090 在 8 路下的实测片时、以及搬运与计算的真实重叠率。在该模型里没有任何“持平”结论，`not_claimable` 明确禁止把它当成吞吐/延迟/质量结果。

**计算侧才是更可能卡人的那一半。** 每个 token 在每个 forward 里要过 200 个量化投影，乘加数正好等于 I8 元素总数 19,267,584,000；一个 clip 50 个 forward，所以「同片时持平」等价于持续 INT8 吞吐 ≥ `2 × tokens × 19.27G × 50 / T`。以 T=150 秒计：

| 每 forward token 数 | 需要持续 INT8 | 占 910A 公开峰值 512 TOPS |
| --- | --- | --- |
| 8,000 | 102.8 TOPS | 20.1% |
| 12,000 | 154.1 TOPS | 30.1% |
| 16,000 | 205.5 TOPS | 40.1% |
| 20,000 | 256.9 TOPS | 50.2% |
| 30,000 | 385.4 TOPS | 75.3% |

**完美的搬运/计算重叠下**，带宽要求反而温和：每 forward 预算 3 秒（150/50），只需 `15.41 GB / 3 s ≈ 5.14 GB/s`。两项合成一条判据：`max(每 forward 搬运时间, 每 forward 投影时间) ≤ T_ref/50`。所以下一趟真机最该量的是**生产 token 形状下的持续 INT8，而不是只量拷贝带宽**；token 数是场景假设、512/660 TOPS 是公开规格，都不是实测，不得当作结论。

**投影段的两条物理下限，以及「1.29 倍效率」这个真正的门槛。** [roofline_floor.py](<artifacts/deploy/variants/convrot/roofline_floor.py>) 用审计权重字节与公开峰值算两条独立下限（[回执](<artifacts/deploy/variants/convrot/roofline_floor_20261208.json>)）：

| 下限 | 每 forward | 说明 |
| --- | --- | --- |
| HBM 权重读 | 0.019 s | 19.27 GB ÷ 1.008 TB/s（4090）；**可忽略** |
| 计算 | tokens × 19.27 GMAC × 2 ÷ 峰值 | 20k tokens 时 4090 1.17 s、910A 1.51 s |

结论一：**投影段是计算受限，不是带宽受限**（权重读只占 1.6%）。结论二：按公开峰值算，910A 的投影下限是 4090 的 **1.290 倍**（660.6/512），因此「同片时持平」等价于 **910A 的投影效率必须达到 4090 的 1.29 倍**（同为峰值占比口径）。结论三：若 20k tokens、150 s/片，则意味着 4090 跑到峰值的 38.9%、910A 需跑到 50.2%——数字自洽，但这 38.9% 是回执里那个未核实的 150 s 反推的，不能当基线；真实基线必须实测。下限不含 attention/norm/AdaLN/编码器/VAE，所以真实片时一定更慢。

**生产形状矩阵与 M tile 门槛：M=16 的测试核不能当性能核。** [production_kernel_plan.py](<artifacts/deploy/variants/convrot/production_kernel_plan.py>) 从审计总量反推出四个投影形状并逐项对上：[回执](<artifacts/deploy/variants/convrot/production_kernel_plan_20261208.json>)。

| 投影 | K | N | 每 block 元素 |
| --- | --- | --- | --- |
| qkv | 5376 | 21504 | 115,605,504 |
| out | 21504 | 5376 | 115,605,504 |
| mlp_up | 5376 | 14336 | 77,070,336 |
| mlp_down | 14336 | 5376 | 77,070,336 |

四种形状相加 = **385,351,680**，正好等于审计的单 block I8 总量；×50 = 19,267,584,000 正好等于全模型 I8 元素数——形状推导是**精确**的，不是猜的。四者都满足测试核的 64 列 panel 与 32 深 K 对齐。

重量读放大：M tile 越小，权重被重复读的次数越多。以 20k tokens 为例，M=16 的测试核要读 1250 遍 → 24.1 TB/forward → 20.1 s，而计算下限只有 1.51 s，**超 13.3 倍**；M tile=256 时 79 遍 → 1.27 s，刚好落在计算下限之内。所以生产核的 M tile 必须 ≥256（推荐 512），否则直接变成访存受限、把 1.29 倍效率门槛彻底吃掉。这解释了为什么 B05 的成果只能算“数值正确性证据”，不能当性能证据。

**最终硬门的验收计算器已固化。** [paired_acceptance.py](<artifacts/deploy/variants/convrot/paired_acceptance.py>) 输入两份配对运行清单（910A / 4090），输出唯一判定；它现在就能告诉你「一次运行必须产出哪些证据」，不需要先占卡。

| 门 | 实现 |
| --- | --- |
| 同输入/种子/音画规格/步表/有效 NFE | 两侧 `identity` 必须逐字段相等，否则 `identity_mismatch` 直接拒绝 |
| 同负载档 | `bucket` 必须相同 |
| 8 卡/8 路并发、预热 | `devices` 恰 8 个互异、`max_in_flight==8`、`all_lanes_overlap`、`prewarmed` |
| 不许微核/缓存冒充 | 每个 clip 必含四段全流水 `encode_text→denoise→decode_video→decode_audio`，`cache_hit` 硬失败，`denoise_steps` 必须等于声明的 `effective_nfe` |
| 质量不降 | 只有 `quality_passed` 的 clip 计入合格数；失败 clip 永不算合格 |
| 失败/OOM 不更差 | 910A 的 `failures`/`oom` 必须 ≤ 4090 |
| 合格片/小时 ≥ 1.00 | `qualified × 3600 / window` 之比，<1 拒绝 |
| 提交→可取完整有声片 P95 ≤ 1.00× | nearest-rank `ceil(0.95n)` 取 P95（含未合格 clip 的延迟），>1 拒绝 |
| 样本量 | 每侧 ≥40 个合格 clip |

[示例判定](<artifacts/deploy/variants/convrot/paired_acceptance_example_20261208.json>) 用合成清单跑出「拒绝」（rate 0.958、P95 0.933 但速率不达标），证明它会真的卡人而不是走过场。16 项测试覆盖每一项门的拒绝路径。

**每 forward 的 token 数已从线上栈源码精确推导出来，且四类投影形状被更正。** 依据：部署栈是 SGLang `0.5.23`，其 MiniMax-H3 stage 源码给出确定公式——帧数 17n+5 对齐、`video_latent_t=((frames-5)//17)*5+2`、视频 VAE 16× 空间/4× 时间压缩、音频 latent 40 Hz、patch `[1,2,2]`；配合 URL 级钉住的官方配置（hidden 5376、50 层、heads 56×128=7168、ffn 14336）。[token_geometry.py](<artifacts/deploy/variants/convrot/token_geometry.py>)、[回执](<artifacts/deploy/variants/convrot/token_geometry_20261208.json>)。

对审计几何 800×448×107@24fps：latent T=32，latent 网格 14×25 → **视频 11,200 token + 音频 178 token = 11,378**（文本 token 另计，未含）。于是「同片时持平」的持续 INT8 要求为：

| 参考片时 | 需要持续 INT8 | 占 910A 公开峰值 |
| --- | --- | --- |
| 120 s | 182.7 TOPS | 35.7% |
| 150 s | 146.2 TOPS | 28.5% |
| 180 s | 121.8 TOPS | 23.8% |
| 240 s | 91.3 TOPS | 17.8% |

比上一轮按 20k token 估的 50% 宽了一倍：真实几何约 11.4k token，门槛是「峰值的三成」。

**四类投影形状更正**（前一轮的 `out/mlp_up` 分解错了，总量仍对）：`qkv 5376→21504`（3×7168）、`out 7168→5376`、`mlp_up 5376→28672`（gate+up 融合）、`mlp_down 14336→5376`；合计仍是 385,351,680/block。[production_kernel_plan.py](<artifacts/deploy/variants/convrot/production_kernel_plan.py>) 已按官方配置与审计总量双向对上。

**参数化生产核发射器已写好但未编译。** [production_i8_core.py](<artifacts/deploy/variants/convrot/production_i8_core.py>) 把已验证的 B05 惯用法（五个 GM、L1/L0C/UB、`init_l1out=True`）参数化成 M/K/N+BLOCKS：qkv 24 核×14 步、out 21×4、mlp_up 16×28、mlp_down 21×4，四形状面板覆盖各有测试；`not_compiled=True`、`performance_measured=False` 是它的显式状态，等下一次授权编译。

**生产核的 L1 分块方案已算清：K 分段后每个 M tile 都能落在已验证的 430,080 B 预算内。** [production_l1_plan.py](<artifacts/deploy/variants/convrot/production_l1_plan.py>)、[回执](<artifacts/deploy/variants/convrot/production_l1_plan_20261208.json>)。

B05 之所以能“整块 A 常驻 L1”，是因为 M=16；生产 tile 下 `x_l1 = M×K_chunk` 线性增长。改成 K 分段（matmul 跨段累加，首段 `init_l1out=True`、后续为 False）后：

| 形状 | M=256 选定 K_chunk | K 段数 | L1 字节 | M=512 选定 | L1 字节 |
| --- | --- | --- | --- | --- | --- |
| qkv | 1344 | 4 | 430,080 | 384 | 221,184 |
| out | 896 | 8 | 286,720 | 512 | 294,912 |
| mlp_up | 1344 | 4 | 430,080 | 384 | 221,184 |
| mlp_down | 896 | 16 | 286,720 | 512 | 294,912 |

四种形状 × M∈{64,128,256,512} 全部能在 **430,080 B（B05 已编译并跑通的本地张量总量）**以内完成；M=256 的 qkv/mlp_up 恰好用满这个已验证预算，不需要假设更大的 L1。真实 L1 容量从未测过——430,080 B 只是“已知可行”的下界，这个限制写在回执的 `open_items` 里；K 分段带来的跨段累加必须在真机上重新做数值验证。

**K 分段的发射器也写好了（源码级，未编译）。** [production_i8_chunked.py](<artifacts/deploy/variants/convrot/production_i8_chunked.py>) 在 [production_i8_core.py](<artifacts/deploy/variants/convrot/production_i8_core.py>) 之上加了分段循环：每个 panel 步骤依次载入 K 片段（`x_gm`/`w_gm` 的段偏移）、`matmul` 首段 `init_l1out=True`、其余 False 累加、最后一次性写回。9 项离线测试用 TIK 记录替身核对：五个 GM 名不变、局部张量形状随 K_chunk、段偏移逐段前进、写回恰一次、整 K 单段时退化回 B05 原结构（一 `True` 后续无）、越界 chunk 与不整除 chunk 被拒。状态字段与基础模块一致：`not_compiled=True`、`device_validated=False`、`performance_measured=False`、`weights_loaded=False`。

**从真实文件的 safetensors 头把布局与 offload 映射钉死了（只取元数据，未取任何张量载荷）。** [weight_layout.py](<artifacts/deploy/variants/convrot/weight_layout.py>)、[回执](<artifacts/deploy/variants/convrot/weight_layout_20261208.json>)。

用 95,424 字节的 HTTP Range 只取文件头，`header JSON` 的 SHA-256 与冻结值 `c1a65ff5…1cd8` **逐字节一致**，因此这是同一文件、未触碰任何权重字节。校验与推导结果：

| 事实 | 值 |
| --- | --- |
| 张量数 / dtype 计数 | 932；BF16 220 / F32 210 / I8 200 / U8 200 / F16 102（与基线回执完全一致） |
| 四类 I8 形状（**实测文件确认**） | qkv [21504,5376]、out [5376,**7168**]、fc1 [**28672**,5376]、fc2 [5376,14336]，各 50 份 |
| weight scale | 200 个 F32，形状 [N,1]，每投影一个 |
| U8 200 | 每个投影片一个 72 字节 `comfy_quant` 量化描述块 |
| 单 block 字节 | I8 385,351,680 + F16 1,741,824 + F32 243,712 + BF16 22,016 + U8 288 = **387,359,520**（18 个张量区间） |
| 全局张量 | 32 个，1,602,308,192 B（BF16 1.596 GB 为主） |
| 逐 block 字节和 ×50 + 全局 | = payload 20,970,284,192 ✓ |

**4090 配方的 offload 映射（精确字节）：** 常驻 10 block + 全局 = **5,475,903,392 B（5.48 GB）**；流式 40 block = **15,494,380,800 B/forward（15.49 GB）**，恰落在上一轮 15.41–17.12 GB 的界内并收窄为上界；每 clip（50 forward）流式 **774.7 GB**。这把「每 block 非量化载荷的拆分」这个待测项消掉了。

**关键设计发现：整张 DiT 可以常驻单张 910A 卡，4090 的 40 层流式在这块卡上不是必须的。** [hbm_budget.py](<artifacts/deploy/variants/convrot/hbm_budget.py>)、[回执](<artifacts/deploy/variants/convrot/hbm_budget_20261208.json>)。

按真实布局与推导的 token 几何（11,378）算字节：

| 项 | 字节 | 说明 |
| --- | --- | --- |
| DiT 权重 payload | 20,970,284,192 | 空间/时间 VAE 与文本编码器不在内 |
| 激活（bf16，含 1.5× 临时量与注意力缓冲） | 2,385,556,992 | hidden/qkv/attn_out/mlp_wide/scores |
| 预留（runtime/kernel/allocator） | 2,000,000,000 | 明示为 allowance，非实测 |
| 合计 | **25,355,841,184** | 910A 32 GB → **余量 6.64 GB，占 79.2%** |
| 同footprint 对 4090 24 GB | 不放下 | 这正是 4090 要「10 常驻 + 40 流式」的原因 |

两种配方对比（纯字节，不含任何计时）：

| 配方 | 每 clip host 流量 | 备注 |
| --- | --- | --- |
| 4090 式 10/40 offload | **774.7 GB** | 15.49 GB/forward × 50；常驻面 5.48 GB |
| 910A 全常驻 | **0** | 只需一次性加载 20.97 GB |

即：若走全常驻，PCIe 那条 774.7 GB/clip 的约束整体消失，只剩计算侧（前一轮的 146 TOPS / 28.5% 峰值门槛）。目标里「按 4090 配方逐层 offload」被写成**起点**，而 910A 的 32 GB 让它成为可选而非必需；是否改成全常驻应当作为同一硬门下的一个候选模式实测比较，而不是默认继承。

**主机侧打包器也泛化并逐字节对上了 B05。** [production_packer.py](<artifacts/deploy/variants/convrot/production_packer.py>)：把已验证的固定形状打包规则（激活 `[rows,K]→GM[K/32,rows,32]`、权重 `[N,K]→GM[N/64,K/32,64,32]`、输出 `GM[N/16,rows,16]→稠密 int32`）写成任意 (rows,K,N)，并给出 K 分段的字节区间（激活段连续、权重段在 panel 内连续，与分段发射器的切片规则一致）。13 项测试，其中在 B05 形状下与 `qkv_i8_slab` 的 `pack_activation_i8`/`pack_weight_panel_i8` **逐字节相等**、输出反打包与 `blocked_mn` 布局互逆，另有逐块覆盖、值无关性、生产四形状尺寸与错误码。

**端到端参考流水线把打包器、K 分段核算术与尾声串成了一条可执行的 oracle。** [projection_reference.py](<artifacts/deploy/variants/convrot/projection_reference.py>)、[回执](<artifacts/deploy/variants/convrot/projection_reference_20261208.json>)、15 项测试。

链路：稠密 int8 → 激活打包 GM `[K/32,rows,32]` → 每核 K 片段切片 → 精确整数 int32 累加 → GM `[N/16,rows,16]` 输出字节 → 反打包 → 尾声 → 模型值。测试在四种情形下断言这条链与「朴素 int32 矩阵乘 + 已冻结尾声」**完全一致**：小形状全链、K_chunk 32/64/full 三种顺序结果不变（整数加法精确，非假设）、每核面板互斥且并集完整、输出按 16 列分块布局逐字核对、生产 K=5376/k_chunk=1344 在 M=2/N=256 下同样吻合。

它给未来的真机跑提供判定方向：**设备结果与这条流水线不一致 = 契约缺陷，不是容差问题**。另含 int32 不溢出边界（最坏 |acc| = 14336×127² < 2³¹）与恒定错误码。

**生产形状基准的「设备会话计划」已离线固定。** [production_bench_plan.py](<artifacts/deploy/variants/convrot/production_bench_plan.py>)、[回执](<artifacts/deploy/variants/convrot/production_bench_plan_20261208.json>)、11 项测试。

对四形状 × M=256 各出一份完整计划：几何与 K_chunk（取自 L1 计划）、内核名（含 `_kc`）、GM/局部字节、host 打包量（激活 M×K、权重 N×K、输出 M×N×4）、每 launch 的整数乘加数（M×K×N，精确）、每核权重重读数（= 步数）与激活重读数（= 步数×K 段数）、**有界验证切片**（4 行 × 4 面板 × K，整数乘积 < 全量 1%），以及 4 条通过条件与 4 条中止条件。`sustained_tops = 2×乘加数 / 中位秒数`，并给出相对 910A/4090 峰值占比公式。

这样真机跑时不会悄悄换成更小或不同的问题：GM/局部字节、内核名、验证切片与通过条件都在运行前固定并可离线复算。

**每 lane 的逐阶段账：文本编码器的 66.71 GB 是常驻 DiT 之后的最大流量项。** [lane_phases.py](<artifacts/deploy/variants/convrot/lane_phases.py>)、[回执](<artifacts/deploy/variants/convrot/lane_phases_20261208.json>)、15 项测试。

基线钉住的组件：文本编码器 `qwen3_vl` 14 分片共 **66,714,912,872 B**，音频 VAE 605,429,308 B（视频 VAE 大小本地未知，按 0 计并明示）。

| 配方 | 每 clip 流式字节 | DiT 占比 | 编码器占比 |
| --- | --- | --- | --- |
| 全常驻（32 GB） | **67.32 GB** | 0% | ~99% |
| 10/40 offload | **842.04 GB** | ~92% | ~8% |

- 两配方之差恰为 774.72 GB/clip（40 层流式 × 50 forward）。
- 8 lane 全常驻合计 **538.56 GB/轮**——必须由 host page cache 承担（RAM 缓存 66.7 GB 编码器，否则每轮 8 次磁盘读）。
- 常驻 DiT 占 24.36 GB，单层编码器 ~1.04 GB → 余量 7.64 GB，**流式编码器层与常驻 DiT 可共存**（无需为编码卸载 DiT）。
- 计算地板：42.82 s/clip（100% 峰值），28.5% 效率 → 150.24 s（与上一轮判据自洽）。

含义：全常驻虽然消掉了 DiT 的 774.72 GB，但每个请求仍要搬 66.71 GB 文本编码器；这是全常驻路线下的主要带宽项，也是 P95 里不可忽略的固定段。

**生产形状基准的编排层（除设备绑定外全部逻辑）已完成并离线验证。** [production_bench_run.py](<artifacts/deploy/variants/convrot/production_bench_run.py>)、10 项测试。

职责划分：`run_benchmark(plan, backend)` 负责确定性算子生成（共享契约）、有界验证切片的期望值（取自整数 oracle）、预热/测量时序、统计（中位/min/max）、sustained TOPS 与峰值占比，以及**失败即关闭**的 receipt（验证不符→`verification_mismatch`、设备异常→`aborted`，都不写 `pass_conditions`）。设备侧只留五个方法（prepare/launch/readback_slice/close 的 `AscendBackend`），在目标机上落盘后同一份编排代码直接可用。

测试用一个按 oracle 计算切片的模拟 backend 覆盖：通过路径、预热不计入测量、切片损坏→拒收、backend 异常→中止、非 plan 输入拒绝、算子确定性与统计校验。这样「跑对了才算数」的判定逻辑不再依赖目标机。
