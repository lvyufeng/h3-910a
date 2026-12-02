# 910A 私有冒烟：原作业回执、解码长度与上机交接

[主任务 #21](https://github.com/lvyufeng/h3-910a/issues/21) · [八项部署矩阵](h3-910a-variant-deployments.md) · 2026-12-02（北京时间）

基线 `f123713`。本轮只改隔离冒烟客户端及其测试，不改服务、权重、模型配方和卡型准入。**4/8 有真 910A 有声结构冒烟、0/8 通过生产验收**。四条历史样片均为 864×480／124 帧、24 fps，不能填到 `deploy-check` 的 832×480。Pika 历史样片是 FL2VA 基座上的 T2VA，不是有条件 FL2VA，也不是独立 Pika Ref2VA。

## T2VA：原提交才有新的恢复回执

[登记 #21](https://github.com/lvyufeng/h3-910a/issues/21#issuecomment-7350236802)。用内存 HTTP stub 对基线 [T2VA 客户端](../runtime/smoke_h3_variant.py)复现三项误判；未发过真实请求，也不据此认定历史作业串单：

| 合成输入 | 基线结果 | 新版结果 |
| --- | --- | --- |
| 只有旧提交应答，GET 返回别的 job/模型，恢复时另传 1344×768／10 秒 | 要求取媒体，并把新尺寸／243 帧和旧 ID 写成通过 | 未关联的记录在任何 GET 前拒绝；冻结的合法记录收到外来终态也不取媒体、不写新回执 |
| 没有原提交记录，给定 ID 后返回同样的外来终态 | 仍生成“原”作业的成功回执 | 缺任一原记录就拒绝 |
| 已有 `submitted.json`、缺提交标记，却按新提交调用 | 发出一次合成 POST，之后才发现不能写应答 | 在任何请求前拒绝，不覆盖、不重投 |

**Keep 私有客户端的作业绑定。** 真实提交前独占写入并同步 owner-private attempt，保存确切表单、主机/loopback/运行根、动态适配器路径（如有）、content-type 和请求体 SHA。收到可核对的 POST 后，把 `submitted.json` 绑定到 attempt 文件 SHA；原 `id` 仍在最外层，兼容已有审计读取。`--wait-id` 要同一主机、端口、运行根、模型、原 ID 和两份关联记录。省略表单参数就使用原值；给出参数只作为断言，不重建 multipart、不 POST。完成或失败时先核终态 ID、模型、prompt、尺寸、秒数字段，以及响应存在的帧数、FPS、seed、创建时间等；只有一致的 `completed` 才尝试同端点取媒体。一致的失败照实记录，不计样片。旧记录、丢失应答、已有输出都保留人工对账，不补造关联或重投；`resume_wait_only` 不作首次端到端时延。记录与摘要是原机操作证据，不能证明端上实际采用了 seed、权重、adapter 或 sampler，也不替代可信设备/租约证明。跨 job 比较逻辑表单，不比较含随机 boundary 的整包 SHA。

固定 boundary 的本地前后对照，两个 Turbo 各 2 尺寸 × 2 片长，加 Pika T2VA、Larry 的各一历史规格，**10/10** 表单和 multipart 字节完全相同。Turbo 两档分别 4/6/3、8/12/3（NFE／video shift／audio shift），Pika 和 Larry 仍各用 6/12/3 的原请求参数，但不是同 sampler。Pika、Larry 仍只收 864×480／5 秒／124 帧，不能用此补丁声称条件 FL2VA 或 832×480 已放行。复制隔离客户端时须配套复制同一提交的[音轨助手](../runtime/smoke_audio_extent.py)与既有 [HTTP helper](../scripts/video_job.py)；不把客户端独立预检装进现网 worker。

## 两条客户端：以实际解码样本计音轨长度

[登记 #27](https://github.com/lvyufeng/h3-910a/issues/27#issuecomment-7350245060) · [单图客户端](../runtime/smoke_singularity_variant.py) · [R6 单图／原 job 绑定](h3-910a-tp2-ref2va-preflight.md#singularity-27只对照同图与原-job)。旧版两个客户端均能在 124 帧／24 fps、音轨元数据约 5.167 s 的情况下接受只有 **1,024 样本／声道 @ 32,000 Hz（0.032 s）** 的合成解码；元数据为 NaN 也误过。新版两者均在文件哈希前拒绝。按历史数字模拟的 **165,600 样本／声道 @ 32,000 Hz（5.175 s）** 仍通过；另覆盖 32/44.1 kHz、5/10 秒对齐帧数、可接受的 AAC padding、空轨和阈值两侧，没有解码历史媒体。

保留各自原有样本数字段和 `audio_duration_s`（流元数据），增记 `decoded_audio_duration_s`（每声道实际计数 / sample rate）。要求三个长度有限且正，**解码长度、流元数据、实际帧数 / FPS 两两相差不超过原 250 ms 冒烟预算**；不是容差放宽，也不保证逐样本完整、PTS 连续、非静音、音画同步或参考质量。正式格仍用 [deploy-check](../tests/video_variants/README.md#4-strict-first-local-av-deploy-receipt-deploy_receiptpy) 和独立规格核对最终 MP4 的精确计数，不用冒烟预算替代部署门。Singularity 不改单图快照、原 POST/GET 绑定、参考缓存策略或历史 50/12/3 配方。

## 可重跑证据

| CPU 检查 | 基线（通过／跳过） | 本轮（通过／跳过） |
| --- | ---: | ---: |
| 通用媒体／请求和部署回执 | 204／0 | 230／0（新增 26 项） |
| Community | 181／1（[R7](h3-910a-mux-vsa-larry-preflight.md)） | 181／1（仍缺现场私有源码 fixture） |
| T2VA／Singularity wire、恢复与长度专项 | — | 43／0（通用套件子集） |

本机 Python 3.12.3、Torch 2.10.0+cpu、NumPy 2.3.5、BLAS 单线程。通用基线／候选 2.343／5.807 s，Community 候选 36.426 s，专项 0.984 s（unittest 用时；非推理时延），候选两套进程 RSS 30,680／845,112 KiB。一次并行中间回归仍检查旧 T2VA 空轨错误文案而失败；使用现实样本数的正例及空轨、截短负例复跑后通过，未放宽门。两个脚本直接 `--help` 均通过；归档的 HTTP helper、模型协议与真实启动器不改。没有新增设备显存、kernel/copy/collective、冷／热或 rank-max 性能、精度或画质数据。LightX2V [既有严格合并断言](h3-910a-tp2-ref2va-preflight.md#整体验收和恢复) 的 1／48 FP32 字差不变更、不计本轮通过。

```bash
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
timeout --signal=TERM --kill-after=5 110 python3 -B -m unittest discover -s tests/video_variants -t . -v
timeout --signal=TERM --kill-after=5 110 python3 -B -m unittest discover -s artifacts/deploy/variants/community -p 'test_*.py' -v
```

| 核心文件 | 基线 SHA-256 | 新版 SHA-256 |
| --- | --- | --- |
| [T2VA 客户端](../runtime/smoke_h3_variant.py) | `ee728be249ecf1935080806ea15ffa644e0eb7d0e1a25d5ff41c07b5e8c115ae` | `ae1894f6fdcd924e1507218ed76ab8ec71cdb7d04f087dd70488623788a3a7a2` |
| [Singularity 客户端](../runtime/smoke_singularity_variant.py) | `41ba8713fb298f9537b66a0344a23e51243d8d31507d9412232a9413346effd6` | `12083e07b499dcb6166d5956766143133616fe5765c1170c1a51078b650346dc` |
| [音轨助手](../runtime/smoke_audio_extent.py) | — | `46d37722687b1c134fc2fdb4f7cc3e946fa3ab929f2809416cb88296d02c07b2` |

## 上机前置与每项第一道门

Project #10 仍返回缺 `read:project`；没有读写活字段。GitHub #21–#28 各 Issue 仍 open、`lvyufeng` 执行，native blocked-by 为空；临时只读超时／EOF 已分开重查，Issue 可用不是资源授权。owned 的实时空闲机器只有 `ts-133/134`（RTX 4090）；同代 `ts-217` 有 15 个计算进程。历史真 910A `ts-58/88` 位于 dormant，两机实时 SSH 认证失败。此次没有 claim、dormant/CI opt-in 或碰其他租约；没有网络发起模型请求、传输权重/媒体或打开生产端口。

**恢复条件：** 恢复 Project 读写；明确哪台同代 8 卡可用于此任务、恢复 SSH（dormant 或 CI 须另有明确授权），再做 live claim。逐卡核实际卡型与物理 HCCS 两岛 `{0,1,2,3}`／`{4,5,6,7}`，锁定独立私有代码、端口、制品与运行分片；不占现网、不关 TP、不换编号 910B，不由历史 lease 推定现权。固定实际运行的 dtype 和参考摘要、冷／热／rank-max、allocator/HBM 与 kernel/通信证据；数值变化先停、复原、登记 [#11](https://github.com/lvyufeng/h3-910a/issues/11)，不默认 widening、BF16、HF32/TF32、clipping 或容差。以下是可恢复后的第一道门，不是已经通过的步骤：

| 独立档 | 固定来源／配方 | 第一项真 910A 复验（随后都需验双 VAE 和完整成片） |
| --- | --- | --- |
| Turbo v1.0 | [LightX2V 4-step v1.0](h3-910a-variant-roadmap.md#2-开发版本先做什么后做什么)，同发布 `ff0edf44b7a96e1b1b4a0c84287dfe9f6a7d133e`，4/6/3、312 targets | [TP8 文本绑定／分段同输入](h3-910a-variant-cpu-continuation.md#lightx2v-22)，再固定条件对照 DiT/解码；动态不换合并 |
| Turbo v1.2 | 同发布、独立 8-step v1.2，8/12/3、363 targets，含 rank16 AdaLN | 另测 v1.2 的首次分歧，保留实际适配器绑定、8 NFE，不能借 v1.0 的结论 |
| HyperFlow Flash | [FL2VA 非量化 14B](h3-910a-tp2-ref2va-preflight.md#hyperflow-23同形状拆分半精度舍入) `6834923e1a9ca4d15a2349a622b6677bea1404cb`，发布源 `dc67ea77de7795a570a41f98dc97e48f66a5828b`，六步 target-only 双时钟 Euler 12/3 | R321 单设备同算子复测与 R323 同岛 TP2 padding/局部舍入/上投影分别核 Half 字；再核完整 47 块、真正分片和音画，不能直接跳双副本 |
| Pika FL2VA | [Pika Flex](h3-910a-variant-roadmap.md#2-开发版本先做什么后做什么) `ca45d99f9b1d1859ffb9dc1cd6bfaaa994257f56` 的 FL2VA 适配器 `8ed6115d…`，6/10 re-noise 12/3 | 真首末帧 producer、锚点 BF16 round→FP32 blend 与实际 FP32 adapter 绑定／FP16 候选精度，保留独立双时钟，不能用 T2VA 片替代 |
| Pika Ref2VA | 同发布但独立 Ref2VA 适配器 `eef684ba…`、独立 [Ref2VA trunk 与 FP32 单图边界](h3-910a-larry-pika-cpu-handoffs.md#pika-ref2va-24)，6/10 re-noise 12/3 | 验证私有实际 FP32 VAE 参考生产、BF16 prompt 分路、原 Ref2VA trunk/adapter 命中，再走单图；不可用 Singularity 或 FL2VA 代测 |
| FastH3 V2 | [独立 8-step T2VA](h3-910a-fasth3-v2-cpu-dispatch.md)，`3da2ddfe1954d9cda4c05b643dc0f26007a655c5`，8/10/3，D128 tile64、80% 稀疏＋全池 learned gate | 同一输入区分同算子重复与两算式后，再过真实长形状严格门；安装私有 provider，50 层/8 NFE，不换稠密或 Omni PDD-8 |
| Singularity | [V2 非量化单图 Ref2VA](h3-910a-tp2-ref2va-preflight.md#singularity-27只对照同图与原-job) `1259cf16cd0b655ba691a32fb46a409142762972`，native 13 片、当前 50/12/3（不是作者限定） | 端上核相同图/表单、参考缓存未命中，追参考条件、初值、DiT 与解码；单图盲评和其它几何另验 |
| Larry | [v4-600 EMA](h3-910a-larry-pika-cpu-handoffs.md#larry-v4-600-ema-28真实分支源码合成-logits) `43a74557ac3f6539db8e0f2a959d03feb7a81480`，6/12/3、seed324/325、259 投影、52 scopes/rank | 优先看最终私有 unpack→双 VAE 的 dtype/autocast/参数；再在 864×480／124f 用新作业核 8 rank 六次实际前向、259 投影实际命中与双 VAE，不重投 159.334 s 的旧失败；四标准格不绕过准入 |

只用各档自己的产物完成 [标准 480p/768p × 5/10 秒、实际前向、盲评与并发](h3-910a-variant-deployments.md#什么算达到可部署)；任何历史首片、CPU 样例或单算子通过都不自动注册生产。现网 `minimax-h3` 与 `minimax-h3-fasth3` 保持不动。
