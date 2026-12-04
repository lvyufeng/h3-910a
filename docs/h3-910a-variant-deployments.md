# 每个选定版本的独立部署状态

[部署主任务 #21](https://github.com/lvyufeng/h3-910a/issues/21) · [项目 #10](https://github.com/users/lvyufeng/projects/10) · [选型范围](h3-910a-variant-roadmap.md)

选中的首、二批都保留；以下是部署执行单，不是新的选型，也不是生产模型列表。每个 ID 分开追踪；Pika 的两个分区不互相替代。现有 `minimax-h3`、`minimax-h3-fasth3` 继续原样运行。备选挑战者与量化衍生版本不自动混入这八个交付项。

| 模型 / Issue | 当前最接近上线的一步 | 下一项必须观察到的证据 |
| --- | --- | --- |
| `minimax-h3-turbo-fl2va-4-v10` [#22](https://github.com/lvyufeng/h3-910a/issues/22) | **首条有声**：真 910A TP8，312 个 targets、实际 4 NFE；864×480/124f/24 fps、AAC stereo。两次热态 152.73 / 71.99 s；同 seed 最早分歧已在文本条件观测到。 | 定位文本编码层，隔离固定条件后的 DiT/VAE 重复性；再测参考和完整时延/并发矩阵。 |
| `minimax-h3-turbo-fl2va-8-v12` [#22](https://github.com/lvyufeng/h3-910a/issues/22) | **首条有声**：真 910A TP8，363 个 targets、实际 8 NFE，同样片规格；两次热态 174.14 / 94.22 s，解码重复不完全。 | 单独定位首处分歧，再补两分辨率／片长、参考模式和并发；不以离线合并替代。 |
| `hyperflow-h3-flash-fl2va-6` [#23](https://github.com/lvyufeng/h3-910a/issues/23) | 真 910A 单卡全 DiT 仅合成行；两卡 HCCL 三投影未过严格数值门。[同形状 CPU 归因](h3-910a-tp2-ref2va-preflight.md#hyperflow-23同形状拆分半精度舍入)分开测了 padding 与分片先舍入，并不解释真卡同算子重复差异。R324 CPU 仅以发布权重测保留 block 1/2 与前后端；[合成六步](h3-910a-conditioned-cpu-trajectories.md)另验原更新。 | 真机先复验 `context_embedder` 同算子重复、只 padding、分片归约和 up，逐项核 Half 字；再验完整 TP、六次前向、双 VAE 与双副本。 |
| `pika-h3-flex-fl2va-6` [#24](https://github.com/lvyufeng/h3-910a/issues/24) | **FL2VA 基座上的 T2VA 首条有声**：真 910A TP8，8 rank 各 312 个逻辑 targets／208 个物理 wrappers、实际 6 次前向／10 次 fresh re-noise。首形状 1,858.092 s，未命中参考缓存的热态 162.719 s；解码不逐字相同。**首末帧仅[公开 Omni CPU 接线](h3-910a-native-cpu-handoffs.md)**，无条件真机样片并不证明有条件 FL2VA。 | 核实私有 worker 的首末帧生产、Pika 而非 Omni 的条件加噪、原 F32 适配器与 Half 候选精度；再测双 VAE、画质及完整矩阵。 |
| `pika-h3-flex-ref2va-6` [#24](https://github.com/lvyufeng/h3-910a/issues/24) | 官方 Ref2VA 81/81 到 910A；独立 adapter `eef684ba…` 全 SHA、624 F32。[已编码 FP32 单图的 CPU 接线](h3-910a-larry-pika-cpu-handoffs.md#pika-ref2va-24)执行公开 Omni 打包、条件写入及 Pika 六步合成轨迹；**无真 910A Ref2VA 前向或样片**。 | 核实独立 Ref2VA trunk 的加载、原 adapter 命中和真实 FP32 参考生产者；再跑真机单图六次前向及双 VAE，多参考另验。 |
| FastH3 V2 8-step T2VA [#26](https://github.com/lvyufeng/h3-910a/issues/26) | 真 910A 核验 14 个 shards、688 tensors、50 个 learned gates 与 65 个其他组件；D128 真卡仅小形状、两策略 73,479 个 Half 字差未通过。[小形状 CPU 归因](h3-910a-mux-vsa-larry-preflight.md)分开核 core 舍入与全池 gate；[832×480 的 CPU 单块](h3-910a-native-cpu-handoffs.md)已运行 14,893 有效行，两者都不是 NPU 等价。 | 核对私有 V2 启动和本地 VAE 解析，先过真实大形状单块 FP16 数值门，再验 50 层、真 TP、8 NFE 与双 VAE；不换 Omni PDD-8 或稠密 fallback。 |
| `minimax-h3-singularity-v2-ref2va` [#27](https://github.com/lvyufeng/h3-910a/issues/27) | **单图 Ref2VA 首条有声**：13 转换分片，真 910A TP8/USP1、encoder TP8、video VAE patch8，首形状 3,672.556 s；不复用参考条件的同实例热态 668.621 s。两次均有实际 50×8 同步记录，解码像素/PCM 不逐字相同。[客户端 CPU 回归](h3-910a-tp2-ref2va-preflight.md#singularity-27只对照同图与原-job)核对单图请求体与原 job，不改历史结论。 | 先确认端上收到相同表单／参考图、未命中缓存，再定位分歧并盲评参考一致性、声音和语义。保留有界预算；50 次是本次 native 配方，不是作者要求。 |
| `minimax-h3-larry-v4-600-ema-fl2va` [#28](https://github.com/lvyufeng/h3-910a/issues/28) | 真 910A 小形状已验单 QKV bypass、双 seed RNG；R324 真 TP8 的 8 rank 各绑定 259 个投影与 52 个 AdaLN cache scopes，但首次 T2VA 在 FP32 目标／Half 源行写入处失败（159.334 s），**无成功 NFE 回执、无样片**。[四格 CPU 回归](h3-910a-mux-vsa-larry-preflight.md)验证了六步合成轨迹；[ts-58 只读预检](h3-910a-larry-ts58-preflight.md)核实最终预置源码直接将音频 latent 交给 FP32 投影路径，尚无运行时 dtype 或算术读数。 | 先验证首个音频投影的实际 dtype/autocast，单列终态扩宽对照与精度决策；再用新私有实例核八 rank 六次真实前向和双 VAE。当前准入仍为 864×480／124 帧，标准四格另验。 |

截至 [R324（含历史终态补录）](h3-910a-variant-r324.md)，**4/8 首条 480p 有声结构冒烟；0/8 完整生产资格**。四条是 Turbo v1.0、Turbo v1.2、Pika FL2VA 基座 T2VA 和 Singularity 单图 Ref2VA，均为 864×480／124 帧；已观测到同 seed 的解码差异，不是精度、质量或稳定服务门通过。[R8 私有冒烟与上机交接](h3-910a-smoke-continuation-handoff.md)补上原作业绑定和实际解码音轨长度检查，未新增样片、放开形状或注册任何版本。

## 什么算达到“可部署”

1. **能从零启动**：锁定全权重或完整派生树、发布源码、FP16／FP32 规则、运行时和并行。获得同代获准主机的 live lease；专用进程与独立端口，运行期无 CPU 权重卸载，无默认 native 或相邻候选回落。标签仅在就绪后给接入方。
2. **按选定模型完整执行**：记录实际 DiT 前向、模态、卡和 HCCS 分组，不只记录请求参数。先在获准服务器保留一条 480p/5 秒有声样片，再补 480/768 各 5/10 秒。以预先固定的规格与真实解码统计跑 [deploy-check](../tests/video_variants/README.md#4-strict-first-local-av-deploy-receipt-deploy_receiptpy)：现场确认 H.264 视频与立体声都可解码；结构检查终片的分辨率、帧数、24 fps 和每声道样本数，不能用中间文件覆盖终片检查。其[尺寸契约](../tests/video_variants/deploy_receipt.py#L61-L66)固定 480p 为 832×480，不把历史 864×480 改填。未签名的本机回执只检查声明的一致性，不代替现场核验或独立 E2E。
3. **没有偷换算法**：原 LoRA 实际激活或显式经过精度批准的新合并派生，角色／动作／对白/声音有参考；快档务必实际使用选定的 sampler 与 NFE，FastH3 V2 稀疏训练对应实现不降级为稠密。材料齐备后再做盲评、时延和同卡吞吐，不把微基准贴到产品表。

## 续跑顺序

- **Larry [#28](https://github.com/lvyufeng/h3-910a/issues/28)**：[ts-58 只读预检与执行交接](h3-910a-larry-ts58-preflight.md)已核最终解包、两路 VAE 接线和首个音频投影的 FP32 文件头。下一步是在 Project #10 恢复读写、另获明确授权并拿到有效租约后，先跑[独立音频 Conv1d 诊断](../runtime/run_larry_audio_projection_probe.sh)，验证原路径的 dtype／autocast、同步行为和扩宽顺序的字差；不把单算子结果视为 VAE／精度通过。经独立精度决定后，再用新作业验 FP32 indexed write、八 rank 六次真实前向、双 VAE 与完整有声片。标准尺寸按[四格回执](h3-910a-mux-vsa-larry-preflight.md)另验，旧失败请求不重投。
- **Pika [#24](https://github.com/lvyufeng/h3-910a/issues/24)**：公开 Omni 的 [FL2VA 首末帧](../artifacts/deploy/variants/pika/pika_fl2va_native_cpu.py)和 [Ref2VA 单图](../artifacts/deploy/variants/pika/pika_ref2va_native_cpu.py)均有独立 CPU 接线，保留各自的条件精度和 Pika 加噪。下一步分别核对私有首末帧 producer、单图 FP32 producer、独立 trunk 和各自 adapter 命中；不借用 Pika T2VA 或 Singularity 的回执。
- **LightX2V [#22](https://github.com/lvyufeng/h3-910a/issues/22)**：v1.0 [文本探针](../artifacts/deploy/variants/lightx2v/runtime_overlay/text_repeat_probe.py#L194)已修正对 `VLLM_OMNI_910A_TEXT_HF_MATH` 的误拒绝。下次实测核对实际绑定、输入和 stream，再分开验证同条件的 DiT、VAE。v1.2 独立定位，不照搬 v1.0 结论。
- **HyperFlow [#23](https://github.com/lvyufeng/h3-910a/issues/23)**：[六步 CPU 轨迹](../artifacts/deploy/variants/hyperflow/hyperflow_cpu_trajectory.py#L77)核对 `(t,r)`、双路 Euler 和只更新目标行；[同形状归因与 TP2 复验门](h3-910a-tp2-ref2va-preflight.md)区分重复、padding、局部舍入和上投影。实机仍须核对实际 scheduler、padding、输入生产者和双 VAE，不能从 CPU 差值推断 HCCL 根因。
- **Singularity [#27](https://github.com/lvyufeng/h3-910a/issues/27)**：同实例重复用两条授权的新请求，先按[客户端回执](h3-910a-tp2-ref2va-preflight.md)核对表单和参考图 SHA，再对照端上参考条件、噪声、DiT 与解码。未确认提交只对账，不重投旧 ID；旧样片不替代 832×480 及其他验收格。
- **FastH3 V2 [#26](https://github.com/lvyufeng/h3-910a/issues/26)**：配对 backend/impl 后，已跑 [832×480／124 帧对应的长序列 CPU 单块](h3-910a-native-cpu-handoffs.md)；修正边缘 tile 分配与预算不符，抽样仍有 Half 字差。下一步核对私有 V2 初始化、本地 [VAE 解析](h3-910a-fasth3-v2-cpu-dispatch.md#独立双-vae-本地解析)和真实 910A 单块严格数值；不注册 CPU fixture 或改成稠密。

试验入口：[Turbo 隔离启动](../runtime/serve_h3_variant.sh)、[Larry 隔离复验](../runtime/serve_larry_variant.sh)、[单次提交客户端](../runtime/smoke_h3_variant.py)、[Singularity 独立启动](../runtime/serve_singularity_variant.sh)与[Ref2VA 单图客户端](../runtime/smoke_singularity_variant.py)。证据见 [R324 及恢复回执](h3-910a-variant-r324.md)、[R323 现场回执](h3-910a-variant-r323.md) 和 [R322 实际音画/时延](h3-910a-variant-r322.md)。禁止在已有生产端口或共享现网代码上试。
