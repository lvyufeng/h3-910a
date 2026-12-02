# 910A 部署复验：最终 MP4、Larry 标准尺寸与 V2 数值对照

[主任务 #21](https://github.com/lvyufeng/h3-910a/issues/21) · [八项部署矩阵](h3-910a-variant-deployments.md) · 2026-12-02（北京时间）

从 `febfdf4` 续接。本轮只做 CPU 合成轨迹、算术对照与结构回执检查。未读取或搬运模型资产、启动设备／服务、生成或解码真实媒体。**4/8 真 910A 有声结构冒烟、0/8 生产验收不变。** R322/R324 的历史有声样片是 864×480／124 帧，不算 832×480 验收。

## 成片回执：最终 MP4 必须有自己的证据

[登记 #21](https://github.com/lvyufeng/h3-910a/issues/21#issuecomment-7348745913) · [校验器](../tests/video_variants/deploy_receipt.py) · [专项测试](../tests/video_variants/test_deploy_receipt.py)。旧校验器 SHA-256 `3c2152cced0a7f566c405e99758eb745a001e1f61d9550c400a86008807a76ef`：本地对同一个合成正例分别构造十个反例，均错误返回 `acceptable: true`，但从未返回 E2E 资格。

- **最终文件：** 中间音频有 227,850 个样本／声道，最终 mux 报的音轨其实只有 1,600 个，旧检查仍通过；缺最终视频 fps、最终 MP4 probe 的样本或时长不符、parsed codec/fps 与录入轨不符也可通过。
- **现场声明：** `verified_on_host=false`、其他验证主机、主机块与部署块的卡型／卡数／精度矛盾、八卡一组或跨岛组，只要旧结构字段正好齐全也可通过。旧 builder 不接 `deploy` 与 `retention`，不能构成必填字段齐全的回执。

**Keep 修正后的本地结构检查。** 核对最终 MP4 本身的 probe、唯一视频／立体声音轨和归一化解析的两路记录；可选中间文件不能替最终文件提供证据。每轨分别比较声明的解码帧数或每声道样本数及本轨时长；容器归一化 duration 是两轨时长较长者，不能把它复制为两个轨道时长。保留时长元数据 1 ms 的一致性阈值，帧数、样本数、尺寸和 FPS 必须精确相符；实测应提供独立预登记的 `--spec`。校验器只核字段，不打开媒体；需要操作者在原机真实解码计数，保留探测命令及输出 SHA。CLI 合成截短反例从误过变为退出 3，恢复样本数和轨道时长后退出 0。

声明的 on-host 检查必须为真、与部署主机相同，host 的卡型／卡数／精度必须与 deploy 相符；物理组必须是 `{0,1,2,3}` 和 `{4,5,6,7}`，不把 TP rank 的逻辑分组写成物理 HCCS。通用八卡契约不证明少卡路径，也不验实际租约、TP 分片、数值或质量。原有未签名、`e2e_promotable: false`、FP16、无卸载、保留期及精确尺寸条件都不放宽。无编号 `910B` 仍只是已有同代声明值，现场使用需要在原机核验，不接收编号 910B。新版校验器 SHA-256 `3d015d837f1bac4d5c8188e802ac5529c75fdc6bc9d0f03728d17dd9300fc45a`。

## Larry #28：四格算术已核，请求门尚未放行

[登记 #28](https://github.com/lvyufeng/h3-910a/issues/28#issuecomment-7348753554)。固定 Larry `larryvrh/MiniMax-H3-Turbo-Lora@43a74557ac3f6539db8e0f2a959d03feb7a81480`、EMA SHA `5f3a626cd72c93a8b9318d6760c510bc5092d2ab13aaba1f932c5bab07a416d3`、原 FL2VA 树清单 `27505a455257e52ba4d56757ab849e8480a4f21b1cfeaa1ffae4035ed6859eb9`，均不加载。用同一重建归档 branch SHA `9009d843a5097f2193d3b1aeb36a679e7ec51d88e655d791738a576a910cd0ea`，以及[发布 `generate.py`](../artifacts/deploy/variants/community/sources/larry_generate.py) SHA `ca8d2f18c71c062f21739e321374e71a451e0db3884327cb6711e973d40f9555` 的形状和更新表达式。用 49 个合成文本行、双声道 latent，视频 seed 324、音频 325，各按外部形状抽一次。保留 12/3 双时钟的六步 Half 更新和音频 slope 乘／除顺序；只将送入原生 packed 写入的两路操作数转 FP32。

[四格回归](../artifacts/deploy/variants/community/test_larry_packed_cpu_handoff.py#L413-L454)执行六次合成 raw-logit 回调，检查每步时钟、位置、mask、suffix、FP32 staging 和归档拆包。以下差数与独立发布公式相对，不是真 DiT、真端上 RNG 或 decoder 对照：

| 请求形状 | 有效 → 对齐行 | 六步 FP32 staging 字差 | 两路末态 Half 字差 | 本次合并测试内 CPU s |
| --- | ---: | ---: | ---: | ---: |
| 832×480／124f（5 s） | 14,893 → 14,912 | 0／11,452,416 | 0／1,398,528 | 0.849 |
| 832×480／243f（10 s） | 28,939 → 28,992 | 0／22,265,856 | 0／2,721,600 | 1.879 |
| 1344×768／124f（5 s） | 37,759 → 37,760 | 0／28,999,680 | 0／3,593,664 | 3.070 |
| 1344×768／243f（10 s） | 73,435 → 73,472 | 0／56,426,496 | 0／6,993,216 | 5.629 |

四个标准形状与原 864×480／124f 的五条标量回执，去掉 `cpu_elapsed_s`、按 `(size, frames)` 排序，以键排序的紧凑 JSON 编码，独立合并回归和单测复跑 SHA 均为 `3a01a9fc4e1e85272eb0532b162783a0987e07f5314dfb0dd13d1d49d1d22daf`。原 864×480 两路末态 SHA 不变。输出音频 latent `[2,32,207]` 或 `[2,32,405]`，不是解码采样数。

**拒绝把 CPU 四格当作私有服务已支持。** [原表单插入的 stub 测试](../artifacts/deploy/variants/community/test_larry_omni_request.py#L529-L623)执行固定 `FORM_PATCH`（SHA `f9f5c53c7fcffd3d79ea6f1754abf298e8991df61f108f1c6d3016694a90a4e6`）。12 组尺寸／秒数／帧数组合只有 864×480／5 s／124f 能到 readiness 检查，其余 11 组（含标准四格）均先拒绝 422；用 stub 模拟缺失或错误 rank 回执是 503，恢复正确 stub 后仍只放历史形状。首次测试包装漏声明 `input_references` 局部参数，修包装后通过；未改原表单。[客户端](../runtime/smoke_h3_variant.py#L85-L105)也固定 Larry 旧规格。恢复真机后先核最终私有双 VAE 入参、autocast、参数 dtype，然后在原历史规格的新私有实例核 8 rank、259 hooks、52 cache scopes、六次实际前向和完整有声片。扩到标准四格须另验客户端与 form、实际 packed/pad、FA/显存预算、双 VAE 和 MP4，不绕过当前门或重投旧 ID；终态扩宽仍未放行。

## FastH3 V2 #26：D128 小形状 CPU 舍入拆分

[登记 #26](https://github.com/lvyufeng/h3-910a/issues/26#issuecomment-7348813495)。固定 `FastVideo/FastVideo-FastH3-8-Step-V2@3da2ddfe1954d9cda4c05b643dc0f26007a655c5` 和公开 Omni `8656334235dcd1c034dc61443fbcf6e3c4550ce3`。发布是 T2VA、8 个真实 NFE、video/audio shift 10/3、tile64、sparsity 0.8、全池 learned gate。本轮仅执行 R323 小形状 `[1,640,2,128]` 的 CPU 原型：复用 [R323 探针](../artifacts/deploy/variants/fastvideo/smoke_vsa_d128_910a.py#L44-L53)的四次 seed323 CPU FP32 RNG、乘 0.25 后转 Half，固定 16 MiB 单 chunk 预算。当前引擎 SHA `9144f7623489c865343429b4e8e4b2bff9db015f56a74a235483492b46037da0`。各跑两次未插桩，另一次只读跟踪，校验结果不因观察改变；独立 NumPy FP64 生成几何、键顺序、core 和全池压缩。

| 同一合成输入对照 | Half 字差／总数 |
| --- | ---: |
| gather、stream 各自复跑；只读跟踪 vs 未跟踪 | 均 0／163,840 |
| gather vs stream（prefix 48、video 121） | 169／163,840（max `3.0517578125e-5`） |
| FP64 独立公式仅最终转 Half vs core、compressed、乘法、加法分阶段 Half | 48,761／163,840 |
| CPU gather／stream vs 仅最终转 Half | 48,756／48,754，各／163,840 |
| CPU gather／stream vs 分阶段 Half | 118／125，各／163,840 |

全部 20 个 `(head,query tile)` 的有序键列表逐项匹配：prefix queries 读 640 个键，video queries 读 256 个键；两路均 425,984 有效行对（全稠密是 819,200），另有 200 个全池 score cells。CPU 两路池化、scores、压缩项和 Half gate 残差逐字同；核心 FP32 先出现 152,326 字差、转 Half 后 251 字差。只替换 gather 的 core 就精确复现 stream 的最终输出，只替换压缩项不改变结果。当前 stream key chunk 是 1,024，**该例每单元只有一次 key chunk**，没有执行多 chunk 累积／重缩放对照。计划最大 chunk 为 5,447,578／1,658,650 B，不是 allocator 读数。

[脚本](../artifacts/diagnostics/vsa-d128-cpu-r7/attribute.py)与[标量回执](../artifacts/diagnostics/vsa-d128-cpu-r7/attribution.json)均已冻结。四次本机运行（两组独立执行）生成相同的 18,510 B JSON，SHA `b7cbf1475619ff0bcae57d080325b4c19ef2ca40ca0e399a0a57fc466f0f4d5f`；root 两次含启动／跟踪／参考的进程总墙钟 4.52／4.48 s，host RSS 264,868／264,576 KiB。多线程输入故意拒绝，未保留错误结果。**Keep CPU 归因，Reject 以它解释或容忍 R323 真机 73,479 个 Half 字差。** 下次获准真机先按同输入固定物理卡、dtype 和真实选键区分重复与跨算式，再对照实际 core/gate 和大形状。不能替代长形状、私有 backend 初始化、训练 gate 权重、全 50 层／8 NFE 或双 VAE，更不能开稠密 fallback。

## 回归与下一道门

| CPU 套件 | 基线通过／跳过 | 本轮通过／跳过 |
| --- | ---: | ---: |
| 通用媒体／部署回执 | 193／0 | 204／0（成片专项 43／43） |
| Community | 173／1 | 181／1（新增 Larry 8 项，私有源码 fixture 仍跳过） |
| FastH3 V2 默认 | 310／3 | 310／3（长序列 opt-in 未重跑；小形状对照独立） |

Python 3.12.3、Torch 2.10.0+cpu、NumPy 2.3.5，BLAS 单线程；套件分别为 1.866／25.097／28.863 s，不是生成性能。没有新的设备 HBM、kernel/copy/collective、冷／热或 rank-max 指标；不替换历史数据。未改私有 launcher、启用逻辑、现网原 H3 或 FastH3 Omni，也没有调整 #11 容差。

GitHub #21/#26/#28 open、`lvyufeng` 执行，native blocked-by 为空。只读查询遇到 EOF 已用 REST 核实；#26 首次写入未确认，读回未发现登记后补写、复核唯一。Project #10 缺 `read:project`，活字段未读写。owned live scan 仅两台 4090 空闲，`ts-217` 有 15 个计算进程；`ts-58/88` read-only SSH 仍认证失败、在 dormant 池。本轮无任务租约，无 dormant/CI opt-in，不用其他任务的租约或编号 910B。恢复 Project 访问和同代主机授权／SSH，取得 live claim 后，再按八项矩阵分别验证真请求与本机解码回执。
