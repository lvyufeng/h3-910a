# 真 910A 独立候选 · 实机记录 R324

[部署主任务 #21](https://github.com/lvyufeng/h3-910a/issues/21) · [八项部署清单](h3-910a-variant-deployments.md) · [R323](h3-910a-variant-r323.md)。历史 R324 仅使用当轮已获租约的 ts-58/88（真 Ascend910A，不是编号 910B）和 ts-134（指定来源、CPU）。保持原生 H3 和 FastH3 Omni，无共享运行时更改，#1/#11 未推进。所有视频与权重留原机。

## 新增两条真正独立的有声候选

| 独立模型／设备 | 实际前向与运行方式 | 864×480／124f／24 fps 的第一次正确端到端 API 墙钟 | 产物 SHA-256 |
| --- | --- | ---:| --- |
| Pika H3 Flex FL2VA 基座的 **T2VA**／ts-58 | TP8/USP1、encoder TP8；每 rank 312 个逻辑 LoRA、208 物理 wrappers；**6 次真实前向、10 次 fresh re-noise**，12/3，不走 Euler | **1,858.092 s** | `9ed1995b386db31efb1716d007db546300f7acd28629c47054d86f330c2ad8a2` |
| Singularity V2 **单图 Ref2VA**／ts-88 | 全部 13 转换分片，TP8/USP1、encoder TP8、video VAE patch8；**50×8=400 条实际同步 DiT records**，12/3，原 inline `input_references` | **3,672.556 s** | `dcf93e994da654e0b2af707f7a2c9d927ab1807a8219262391a12c8153881dac` |

两件均以原机 H.264 + AAC 32 kHz 立体声完整解码为 124 帧／约 5.167 s、165,600 samples/channel、音轨 5.175 s；六个采样亮度帧均不同且非平坦。Pika 952,788 B，左右归一 PCM RMS `.141604/.258231`，左右差 RMS `.253534`；Singularity 697,280 B，左右 `.062676/.062148`，左右差 RMS `.004827`。这证明音画结构和基本信号，**不证明提示词、角色参考和时序语义**。两条都是首形状编译占主要部分；非质量、精度、稳定性能或 P95。

加上 [R322 的两档 LightX2V](h3-910a-variant-r322.md#第一次完整音画两档独立候选均通过结构冒烟)，共 **4/8 首条 480p 有声结构冒烟、0/8 完整生产资格**。Pika 这一条是 **FL2VA 基座上的纯文 T2VA**，不证明带首尾帧的 FL2VA，也不计入 Pika Ref2VA。此页的历史终态补录仅整理已发生的 R324 结果；本次未新启 NPU 或服务，Project #10 当前字段因权限不足未核。

### Pika 回执

1. 第一次基座装入后，真实 CLI 给 worker `"peft"` 字符串而不是 Enum，8 rank 在 `.value` 失败；未 POST。精确 PEFT 门支持 string 或同值 enum，拒绝 distill/任意其他。
2. 新端点实际 312／208 ×8 绑定完成。原 `video_gen_00ec48dde9a148bc9b17b754823b4c17` 148.705 s 失败：发布 packing 输出 `[B,N,D]`，native `MiniMaxH3DenoiseBranch` 要 `[N,D]`，报 `1 != 14985`。只移除已核 B=1 维；实机同样校验 initial 和每次 noise，保持视频 `[1,37,24,30,54]`、stereo audio `[1,207,64]` 的公开形状与原算术。该终态后清除旧八卡进程群，没重发原请求。
3. [真实首条](https://github.com/lvyufeng/h3-910a/issues/24#issuecomment-7298782861) `video_gen_69f9e95b062b4867a2df9c0c85388c4b`：CANN 首编译，API 报告峰值 26,198 MB，客户端轮询+验收 1,861.294 s；真正的 [原机审计](../runtime/audit_h3_variant_r324.py) SHA `d67bf6c11e5f9579bf86d5dcb15f1aaefdaf3d5945a4b9fbc54ebd685ae506b5`；每 rank 3,780 次同义 R126 NaN 兼容。
4. 同八 PID、同输入/seed324、**未使用参考条件缓存**，全新 warm job `video_gen_d2e56f3989f549dbbfd205544ba0f2ac`：**162.719 s API**（165.114 s client），报告峰值 24,556 MB，953,762 B，SHA `e383cff901166662df0415c6564cc899db60890ba26a2fbd4686c7dfc0a4706d`。首条和这条不是逐位相同，原机解码亮度 **124/124 帧不同，PSNR 18.686 dB**；PCM FP32 **331,200/331,200 words 不同**，差 RMS `.1033482`。只有一次真正 warm 数据，不外推稳定值。两条原片和 receipts 均保留，清理 173 私有进程、19 stale IPC。

**独立 Pika Ref2VA 仍未运行。** [官方 Ref2VA 81/81 树](h3-910a-variant-r322.md#ref2va社区模型和独立并行路径)和 [Ref2VA adapter 的 SHA 核验](h3-910a-variant-r323.md#其他路线的真卡证据与边界)属制品证据。[Ref2VA manifest](../artifacts/deploy/variants/pika/manifests/ref2va.manifest.json)固定独立 trunk、`fp32_conditioning_v1` 和 `renoise` 6 次／12/3；[当前 Pika hook](../artifacts/deploy/variants/pika/pika_request_hook.py)仍只接 T2VA。没有单图 Pika Ref2VA 前向或音画回执。

### Singularity 回执

- [R324 精确缓存入口](../runtime/seed_singularity_r324.py) 只在新 root 复制 R323 同机且 SHA 逐件核对的**两对 FA .o/.json**，视觉 `[1,16,29440,80]`、DiT `[1,7,30208,128]`；R323 几万个 transient CANN 元数据多数随失败退出删除，**未**作为持久 cache 复制。权重、条件和 VAE scopes 不动；更新执行器 5,900 s、客户端 6,150 s 独立预算。
- `video_gen_7a4243afcc1642ac84dc4845577ec112`：已按独立新请求提交一次，原参考图 `6a7eb46d…e61e1`，seed323。R51 image pad rank0 190/999、其余 183/962；VAE 兼容 rank0–6 各 504、rank7 252，video VAE 区段各 456.603–469.048 s。实际 DiT 首步 rank max 407.141 s、第二步 107.979 s，其余约 11.3 s，分步最大值累积 1,059.672 s，不是端到端。至少50个计时行失去了 rank 前缀，不把匿名值编给某 rank。首条信号结构验证和 raw job receipt `6fe98033a3896566d6ea66c90bede26ab917a68f42bc2824102236e79d431f93`；不是人与参考图一致性。R323 以超时失败的旧 ID 未 replay。
- **同实例热态，未复用参考条件。** [#27 首条前向检查点](https://github.com/lvyufeng/h3-910a/issues/27#issuecomment-7298664182) 之后，原同实例的新作业 `video_gen_e37aacfb108f4ac5959f4f1b730197b5` 用同单图／prompt／seed323、864×480／124 帧；**668.62100822 s API**（670.401 s client），API 报告峰值 27,202 MB（首条 27,330 MB）。实际 50 次前向、每步 8 条同步记录；分步 rank-max 累积 **647.602 s**（首条 1,059.672 s），不是另一项端到端数字。热态 MP4 SHA-256 `f786c8923a47f64df520546cc42491a9e676d52c9dfc33cb000db96bf2f01bc2`，回执 SHA-256 `04e01880c6f01041bb68bb145f50b8d11402d3f3e324528ceb53186ed4d464a0`。与首条相比，解码亮度 **124/124 帧不同、PSNR 41.80679 dB**；PCM **331,200/331,200 words 不同、差 RMS `.00613369`**。仅一条热态；不是放行容差、参考质量或稳定服务时延。历史清理 173 个私有进程、19 个 sockets；媒体留原机。

## 其他候选推进

- **FastH3 V2**：ts-134 → ts-58 单方向 TLS，精确 **18/18、70,099,657,426 B**，14 真 BF16 LFS 分片原始 SHA 对照/官方 Git-small identities 均一致，receiver receipt `d3ad77fb86fecc122a7bc16e90f2db70e22680f74496f6756ac4455934209e15`。并独立复核源和真 910A 本机树，共 688 tensors、50 learnt gate 与 65 个实 encoder/VAE 组件（77,770,657,043 B）；ts-58 组装 receipt `f6fa36c5f80eb9283b30b9fbbb795c03c1ee17ace923141bc7ddbb31f3673069`，源 `3810fd40ec791856b9318f79ad08fc630cc87c032e8e8e8649ce16fdbf95431e`。凭据销毁。已验 [本地 VAE handoff](../artifacts/deploy/variants/fastvideo/v2_local_vae_handoff.py)，未把官方 `hf://...@revision` 改成假的 provenance。[Native 上下文适配器](../artifacts/deploy/variants/fastvideo/v2_native_vsa_adapter.py) 修正了 MRO 会优先执行 inherited dense 的问题，明确 alias 选定非稠密 `forward_npu`，Torch CPU 50 测试（49 执行、1 no-Torch-only skip）；不是全长性能或真实权重 NPU 启动。
- **HyperFlow**：真实 released blocks 1/2 及各前端／refiner／双时间／双头，ts-134 **CPU-only**；77 真实 tensors（61 BF16、16 保留 FP32）、22 个低秩 factor pad，实际加载 2,483,954,816 B，真正独立 `(t,r)` 2 paired times，7 合成 rows；视频 `[4,96]`、音频 `[1,32]` 有限 FP32。source Git config/index + 5,365,163,944 B shard SHA 全验。固定保留层不压缩编号、contract→actual model spec、冻结叶子梯度后才填参数；CPU 1.107 s 运行不能当 NPU 性能。同一发行全 47 block 的 CPU 实验限 730 s，无成功回执，不提升。成功 receipt `19464c8ef780a63092df10ee5cf346d5f21bf772ac1648bbc1718ed15d84dd91`。
- **Larry [#28](https://github.com/lvyufeng/h3-910a/issues/28)**：独立 [worker](../artifacts/deploy/variants/community/larry_worker_hook.py)／[launcher](../runtime/serve_larry_variant.sh) 在 ts-58 完成 artifact/源 SHA 准备；真 TP8/USP1 **8/8 rank 启动，每 rank 259 个投影和 52 个 AdaLN cache scopes 已绑定**。这不是投影实际命中或出片证据。唯一原始请求 `video_gen_5d023d573ff84d20aa250c286df681c5`（T2VA，864×480／124 帧）在 **159.33374858 s** 确认失败：首次 packed forward 的 `IndexPutV2` 要求 FP32 目标与 Half 源的 dtype 一致，异步错误在 `fill_timesteps` 同步时浮现。**0 次成功 NFE 回执、无 MP4**；终态回执 SHA-256 `1d7c472148a0cffb21429bdcb53f700e8b56d0277865fe651714c436ee3d3ff1`。历史清理 173 个私有进程、36 个 IPC sockets。另行恢复并本地验证 packed 输入处的精确 widening；保留发布的 Half 采样、双 seed／dual-clock，不改成 Pika re-noise 或裸 native Euler。无修复后的真卡运行结论。
- **Turbo [#22](https://github.com/lvyufeng/h3-910a/issues/22)**：[上轮四阶段实测](h3-910a-variant-r323.md#turbo找到了第一个有观测的分歧) 中 v1.0 最早观测到分歧的部位仍是文本条件。独立审查 private encoder `689d58ab…` 发现实际 `encode_ids` 先返回 BF16，pipeline 再转 Half；不是原 R124 全 FP16 路，也尚不是数值分歧根因。[纯文本探针](../artifacts/deploy/variants/lightx2v/runtime_overlay/text_repeat_probe.py#L84-L100)记录内部边界、真实 BF16 返回及其 CPU Half 转换镜像；镜像不是 pipeline 的实际设备广播。探针未实卡运行，下一次匹配前须核对它的[环境门](../artifacts/deploy/variants/lightx2v/runtime_overlay/text_repeat_probe.py#L321-L332)和 [Turbo 启动器](../runtime/serve_h3_variant.sh#L130-L137)对 `VLLM_OMNI_910A_TEXT_HF_MATH` 的不同要求。

## 2026-12-02 恢复：Larry packed 写入修复，只做本地验证

- [#28](https://github.com/lvyufeng/h3-910a/issues/28) 的旧请求使用 seed 324（Larry 音频流 seed 325）、原 EMA SHA-256 `5f3a626cd72c93a8b9318d6760c510bc5092d2ab13aaba1f932c5bab07a416d3` 与原 FL2VA 树清单 `27505a455257e52ba4d56757ab849e8480a4f21b1cfeaa1ffae4035ed6859eb9`。保留旧试验目录与终态，不重提原请求。
- [修复](../artifacts/deploy/variants/community/larry_native_denoise.py)：只把传进原生 `forward_kwargs` 的两路 `[N,96]`／`[N,32]` 操作数扩宽到 FP32，与原有目标 buffer 同 dtype、同设备；不改 Half 采样状态、两路 RNG、双时钟、raw logits、权重或 VAE。CPU Torch 2.10.0 先复现原 indexed write 冲突，再验证 FP16/BF16 代表值（含 signed zero、subnormal）的回转逐位一致、两路状态及原 buffer 不变；这不是 910A 数值通过。
- [恢复入口](../runtime/serve_larry_variant.sh) 仅供重新取得授权和有效租约后的 `ascend58` 使用。独立新私有 runtime/control/run、loopback `28491`；预检原失败/cleanup 回执及旧进程/端口，重新核源、EMA 和 FL2VA 树身份，缺任一 rank 的活绑定回执（259 projections／52 scopes）时不接请求。保留单次 POST 回执；响应不确定先按原 ID/服务日志对账，不复投。新请求还须核对实际 6 NFE ×8、259 命中、两个 VAE、完整 MP4、API 墙钟与显存，不能从启动回执外推。
- 本轮没有 NPU 真机新请求、权重传输或生产变更；新候选／恢复计时、rank-max、kernel/collective 命中和 NPU 数值尚未测。GitHub Issue 可读写，但当前凭证缺 `read:project`，Project #10 字段未读取、未改。`ts-58/88` 的 live probe 无法 SSH 认证，`ts-217` 当时有计算进程；未领取任何租约。恢复条件是可读写 Project #10 与获准同代主机的有效 live claim。
