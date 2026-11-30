# 真 910A 独立候选 · 执行回执 R321

跟踪 [#21](https://github.com/lvyufeng/h3-910a/issues/21)；以 [8 项独立部署清单](h3-910a-variant-deployments.md) 为目标。不改变原生 H3 49 NFE、现网 FastH3 Omni PDD-8 或 #11 数值审批门。以下实验证据尚不足以注册生产新模型。

## 已确认的实机结果

### HyperFlow 14B：完整 DiT，单卡仅窄合成输入

- 用 [流式加载和真实运行](../artifacts/deploy/variants/hyperflow/run_real_forward.py) 在 `ts-58` 真 Ascend910A：固定 `6834923e…` 的 6 片加 config/index 共 **8/8 文件重新核 SHA**，全 **708/708** 参数常驻（692 FP16、16 FP32，200 个因子矩阵按 rank64 补零）。27,558,143,616 B 设备参数；FP32 岛逐参数确认，HF32 关闭，无运行期 CPU 权重 offload。
- 只测 **128 个合成 packed rows**（text 64、video 62、audio 2），执行全部 47 个非裁剪 DiT block 和双输出头。两头有限、FP32 输出分别 `[62,96]` / `[2,32]`。NPU 同步后的首次 forward **552.838 s**（TIK FA 形状已单测，DiT 张量其余算子仍可能含首次编译），重加载耗时 **138.34 s**，分开计。最大 allocated **26,584 MiB**，最大 reserved **26,834 MiB**，设备单卡 `32,740 MiB`；结束尚余 `5,852 MiB`。
- 第一次 870 s 预算在 646/708 张量之后过期（首片 519.8 s），停止而非提升半套。另一次同进程同输入 first/repeat **42.029 / 0.231 s**，但两头合计绝对和值从 **38,200.79 变为 38,037.22**。再用[逐层同步 trace](../artifacts/deploy/variants/hyperflow/trace_repeat.py)比 61 个边界，**57 个变化**；第一处分歧是进入注意力前的 `context_embedder`：18/344,064 个位置不同，max abs `0.000244140625`。最终视频输出 max abs `1.3179607391`（5,952/5,952 位置不同），音频 `0.0763030350`（64/64）。不能归咎于稀疏、缓存或 FA 单点：后续先隔离该 FP16 线性以及是否是首编译路径，用同输入多次复测，**不采用 0.231 s 为产品结论**。不从 128 rows 推断 480p、六步约 15k rows、4 卡或并发。本轮没有编码器和 VAE 串联、视频成片或和 BF16 发布实现整模数值等价结论。
- 独立投影复核使用真实 `[5376,5120]` 权重与相同 `[1,64,5120]` 输入：5 次 FP16 `F.linear` 相对首轮差 `[0,15,17,20,16]` Half 字，四个后续结果也不同；拆 `mm+add` 和 FP32 计算后转 Half 均仍变化。`torch.use_deterministic_algorithms(True)` 单独试验 6 次仍有最多 **24 个** `F.linear` Half 字相对最后一次不同；简单 FP32 扩宽或该全局标志都未解决。后续要固定 Ascend/CANN 的本地算子编译配置并用 CPU 独立 reference 衡量归因，不能认为等待同步即通过。
- 同一张卡的 TIK FA preflight，BHND `[1,56,64,128]` / `[1,56,128,128]` 对 FP32 SDPA 后转 FP16 的 max abs `6.103515625e-5` / `3.0517578125e-5`，独立 shape 冷墙钟 `57.54 / 23.08 s`，不是模型内计时。两种精度的基础矩阵乘法均命中预期结果。

### Turbo：使用真实 Omni 动态管理器，不合并

- [混合 rank loader](../artifacts/deploy/variants/lightx2v/runtime_overlay/overlay.py) 以公开 `8656334235…` 和精确私有 `0.30.0+npu` 文件为基准。v1.2 真文件通过 CPU manager 加载审计：363 逻辑 targets（312 rank128 + 51 rank16）、52 gate/up packed、scale 128/128 或 16/16、8/12/3；既不借原 FlashGen，也不在请求校验失败时跑裸模型。
- [真投影 NPU canary](../artifacts/deploy/variants/lightx2v/runtime_overlay/smoke_npu.py) 在 `ts-88`：使用真实第 1 基础分片和真实 Turbo v1.2，建立独立 singleton HCCL 组。在实际 manager 绑定首块 Q/K/V（三个独立 A/B）和 AdaLN；rank16 上传至实际 rank128 buffer，尾元素核为零。激活输出与同样 `addmm`/padding 参考完全一致：QKV **344,064/344,064**、AdaLN **387,072/387,072**；停用恢复两路原位输出。比不补齐的两次独立 GEMM，QKV 有 **3 个 Half 字不同，max abs `3.814697265625e-6`**；AdaLN 0。激活/首次 H2D/编译合计 71.518 s，不作模型时延。NPU 对切片触发一次非零 storage-offset 警告，该组未用于质量验收。初试因未初始化 TP group 拒绝，次试过度限制 key 必须含 `transformer.`，按实际 manager 相对/绝对名后成功。保持服务级精度门和全部 rank 验证。
- [私有动态启动](../runtime/serve_h3_variant.sh) 与 [一请求客户端](../runtime/smoke_h3_variant.py) 增加受锁 `--dynamic` 路径。Worker 初始化前装入精确 overlay；路由要求精确 alias/path/scale=1、实际 sampler 同时要求 adapter active/匹配 8/12/3。原 `--experimental-composed` 不替代它。仅绑定 `127.0.0.1:28471`，TP8/USP1、encoder TP8 是候选配置。逐次修复 venv symlink、Omni positional、注册类、indexed `FL2VA` 入口和已核本地 VAE 模型代码授权。最新完整八卡尝试中，5/8 rank 完成真实加载、363 targets 动态绑定；rank 1/2/4 停在 Gloo TCP `connectFullMesh` 对等连接等待（通过只读 GDB 栈确认），没有请求和成片。例：rank0 完整加载 220.851 s，加载器报告 20.5414 GiB，活跃 worker 设备占用 26,456 MiB；停滞 rank 8,334 MiB。已终止该精确私有 run 和残留；通过本地 `GLOO_SOCKET_IFNAME=lo` 切换重试。任何 `HTTP 200` 仍需 8/8 rank、真实请求实际 NFE 和媒体复验才进独立部署验收。
- Loopback 重试：绑定 `GLOO_SOCKET_IFNAME=lo` 后，8/8 rank完成模型与 363-target LoRA 初始化。真实 loader 各 rank 20.5414 GiB、212.953–217.993 s；`/v1/models` 仅返回正确 ID。唯一 864×480／名义 5 秒 t2va（seed 321、scale 1、12/3）确实进 DiT，八 rank 都确认计划 8 NFE；日志只观察到 **1/8**，首个未分段的进度计时约 443 s，实际使用的 TIK 形状产出 `b1_h7_n15488_d128_br128_bc352_c32_k15448_v3`。执行器 600 s RPC 截止，原始 job `video_gen_a303c9b185c043a5a075b1a46c174409` 终态 **failed，作业错误码 500**（服务报告 **621.171 s**）且无 MP4。客户只用 GET 恢复，未重投。`storage_offset` 警告在首轮真实 encoder 请求仍可见，保留精度门。快档下一次先验证实际 attention 编译/运行耗时，显式 `VARIANT_RPC_TIMEOUT_S`（默认 1800，外层仍限时）和 `VARIANT_STEP_TRACE=1` 做诊断，不把延长 timeout 当加速。接口失败前的 120 帧是请求元数据，不是媒体；客户端下次显式请求 124/243，且完整解码比对。

### 其余候选

- **Larry v4**：[真实原生 QKV activation-bypass](../artifacts/deploy/variants/community/larry_bypass_canary.py) (`ts-58`，singleton HCCL) 用真 BF16 基础权重显式转 FP16和真实 `5f3a626c…` LoRA，A `[64,5376]`、B `[21504,64]`、16 行输入。启用/与推荐算式/复测、停用回 baseline 各 **344,064 字逐字相同**；原参数 SHA 前后一致。没有 sampler、259 hits 或 TP8 实机。因此保留 activation-bypass 路径，不给复制集群或 6 步音画速度结论；row gather-first 的 TP 代价另测。
- **Singularity V2**：指定 Linux 下载机已完整锁定 `38a30cbf0f29fe143a9a8f3508136b8d437b7b8f71ec93a74fed8bea3333c739`、**66,280,498,488 B**；另一次 SHA+真实 header `535` keys（522 BF16、13 F32），无转换或 NPU 执行。相应发布版 Ref2VA 基础树也已在源机核齐（见下）；下一步按固定源分片转换，不以 FL2VA transformer 替代。
- **Pika**：实现实际 native 18-kwarg scatter/gather callback，并依 v0.30 `stacked_params_mapping` 证实 manager 有三个独立 Q/K/V A；磁盘融合 QKV 只有一个 A 的限制**不适用于动态绑定**。原六步不是 Euler：继续在独立路径接 FP32 双模态 re-noise 和每请求 generator；不关闭历史原生有限值 guard、不改现网。不认定 Pika 已运行真实 DiT。
- **FastH3 V2**：[精确上游稀疏算子源码](../artifacts/deploy/variants/fastvideo/upstream_vllm_omni/PROVENANCE.json) 及 [score/gate 复现](../artifacts/deploy/variants/fastvideo/vsa_h3_replay.py)。`ceil(.2*target_tiles)`、强保 prefix、带训练 `gate` 的全 block 压缩残差已按源实证；**带 gate 时未入选块仍能贡献压缩项**，已修正早期误解。上游 NPU 分支实际走不带 gate 的 dense SDPA，故仍拒绝以稠密结果标 V2；需要真正的 910A TIK/TBE/AscendC 实现及单层数值证据。

## 传输与验收

两台 FL2VA 各 **81/81 对象／144,051,182,625 B**；本轮重验所有文件 SHA，索引 `27505a455257e52ba4d56757ab849e8480a4f21b1cfeaa1ffae4035ed6859eb9`，尾网直传、不经工作站。ts-134（只下载、无 GPU 推理）另已核官方 Ref2VA **81/81／144,051,182,613 B**（`42ed227e…`，索引 `6f4d5fd4c76039feaf1a98e4d048769565cc2cf176c0ff1416d1d8f22f0571e4`）。源目录的 VAE 经两分区精确等 SHA 后复用；13 个 Ref2VA transformer shard 完成且不与 FL2VA 混用。Ref2VA 尚未传入 910A。三台均已退出本轮进程、清掉私有残留 sockets 和临时传输凭据、释放租约；保留验证权重、编译缓存和回执。微基准和超时不进入 5/10 秒性能表。测试：814 个候选与验收用例（其中 18 个 Torch 路径仅在本机无 Torch 时跳过），22 个既有功能回归通过。
