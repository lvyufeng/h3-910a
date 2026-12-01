# 真 910A 独立候选 · 实机记录 R323

[八项部署清单](h3-910a-variant-deployments.md) · [主任务 #21](https://github.com/lvyufeng/h3-910a/issues/21) · [R322 有声样片及延迟](h3-910a-variant-r322.md)。只使用明确获准的 ts-58/ts-88（真 Ascend910A 8×32 GiB）和 ts-134（下载、CPU）。现网原模型、FastH3 Omni、#1/#11 未改。以下探针、模型真实前向、音画、精度、生产分别计数。

## Turbo：找到了第一个有观测的分歧

[逐请求工具](../runtime/run_turbo_repeat_r323.py) 和 [#22 四阶段证据](https://github.com/lvyufeng/h3-910a/issues/22#issuecomment-7295703716)：两次真实 v1.0 请求同一个 8-rank 进程、同 prompt/seed 321/864×480/124f/4 NFE，无参考条件缓存；原始 IDs `video_gen_1edd1a9944ad42f3a9128c749572316e`、`video_gen_8bfe3f0aaefe470c83ebb7447f59b244`，各以 GET 确认完成。

| rank 0 观测 | 两次输入相同的执行是否逐字相同 |
| --- | --- |
| token tags `[49]` | 是 |
| 文本条件 Half `[49,5120]` | **否；最早被观测到的分歧** |
| 初始视频/音频 FP32 noise `[14985,96]` / `[414,32]` | 两路都相同 |
| 第一步 DiT 输出、VAE 前 latent | 音画两路均不同 |

四阶段只有 hash 出主机。独立的 VAE/DiT 稳定性没有被证明；需要冻结已算输入的独立诊断（而不是上线一个近似 cache）和编码层级量化定位。R322 的同进程两次暖态仍不是 P95；这轮 hash+D2H 同步非性能。SSH 同时中断三台，重连后按硬盘保留的原始 ID 对账，未重投，第三次未提交。退出并清理了 173 个本轮私有进程/36 个 IPC sockets。

## Singularity V2：完成权重、服务启动与单图请求接入

- ts-134 → ts-88 **直接 TLS**：18/18 验证，13 个实际 FP16/F32 native grouped-QKV 分片共 66,280,485,392 B，含控制对象传 66,280,533,627 B，manifest SHA `040d61082a9574ead88ff9b6612f40961604e6999bfee08d353841facc285663`。重复核 readback、官方 Ref2VA 资产、完全独立模型根；传输凭证和私有监听均清理。未经过控制机权重中继。
- **拒绝 TP2/USP4 resident**：[全八 rank 真实 OOM](https://github.com/lvyufeng/h3-910a/issues/27#issuecomment-7295382487)，已分配 31.51–31.68 GiB，下一 20 MiB 分配失败，**零 POST**。第一次改 TP8 的 Python `-I` 拦截自有模块导入，修正后 TP8/USP1/encoderTP8 同一权重、八 rank 完成加载并绑定实际 910A FA；不加 CPU 权重 offload。端口 28478 仅 loopback。
- 首条实图 `video_gen_7fc2fea3f5924dddb3130537874d2556`：同一 864×480 真实服务请求、单图 `input_references`、`ref2va`、native 50/12/3（非发布者 NFE 声称）。在官方 `video_vae/vae_cnn.py:79` 图编码 packed `reflection_pad3d` 报不支持，**622.696 s / 0 已观测 NFE / 无 MP4**；实机回执 SHA `3be1dc7ceccfdf2c2bf268e31c0771af69acc03e01f7d491e74241b63bb1cd19`。清理失败服务 173 私有进程及 36 sockets。未发送第二份旧请求。
- [R51 格式 shim](../artifacts/deploy/variants/community/singularity_reflect_pad.py)：仅真实 `model.encode_images` 前后，线程内将 5D packed reflect 输入转 NCDHW，再调用**同一个** kernel；FP16/FP32 六个原机对照，包含 signed zero、±Inf，**0 字差**、还原。探查的第一版 legacy hook 未启动；新 VAE wrapper SHA `17db6448a5d34ddba8e0e0c15ef91f1b6d858c114a5fda540af3237e850f546d`，其余 pipeline/权重不改。[#27 新作业](https://github.com/lvyufeng/h3-910a/issues/27#issuecomment-7296264161) `video_gen_167e6b0e9aaf427fb673f1b1ba2c9e25`，全新私有实例 28479，照旧精确只 POST 一次。

- 新作业实际完成 **50 次 DiT、每步 8 条同步记录（共 400）**，seq 30,208。真实图像兼容 rank0 `190/999`（转换／调用），rank1–7 各 `183/962`。头两步 rank max 427.562/108.899 s，其余约 11.2 s，50 个 rank-max 累积 1,078.579 s（非总时延）；`tqdm` 吞了 50 条 rank 前缀，未强行归属。去噪回执 SHA `5bf9cca0522f7d0ded74cfd681613beaddd1c34f24c2dd3d5f18f414fcd03f64`。原客户端等 2,860 s 后退出；**原 ID 经 GET 确认终态 HTTP 500 `failed`，API 3,420.807 s**。执行器的 3,400 s collective RPC 总超时覆盖图编码、50 步与视频 VAE；达到超时前 CANN 私有编译仍在增长，视频 decode 没有完成证据，**无 MP4**。保留 [原有终态审计](../runtime/audit_singularity_r323.py)，终态回执 SHA `8e562b49db05f8cb06fe2a41ae9128b858ad70ec757ad3f6f9d368619cd273d1`。未重发；清 21 个剩余私有进程/37 个 stale sockets，三条本轮专用 loopback 均关闭。下轮保留本机同源编译缓存，延长独立 RPC、客户端和租约预算，确认双 VAE / MP4 完整再报有声。

## 其他路线的真卡证据与边界

- **Pika FL2VA** ([#24](https://github.com/lvyufeng/h3-910a/issues/24#issuecomment-7296177835))：真 checkpoint F32 624 tensors，CPU pack 312 逻辑／52 合并 gate-up／156 独立 Q/K/V；在 ts-58 **实际 Omni manager 首个 QKV** 挂了三个独立 A/B。一次 V 差 1 Half word + 偏移诊断 warning 后，用相同 strided `addmm(out=…)` 独立重算和重复调用，**344,064/344,064 Half words** 均一致，关 adapter 恢复全部；不融合路径 V 仍差 1 word（`7.62939453125e-6`），警告仍有。实际 Half manager 对原 F32 factors/F32 math 后圆整，3,924/344,064 words 差、max `0.0009765625`，不是批准容差。FC1 只验证打包，没有真 FC1 或全 312 激活运行。独立 Ref2VA artifact `eef684ba…` 在 ts-134 重算全 2,767,274,120 B SHA, 同样 624 F32、独立 release，不证明参考生产者/音画已接。
  源码已给下一轮 [独立 T2VA 启动器](../runtime/serve_pika_variant.sh)：312 逻辑 targets → 208 物理 wrappers，真正原模型实例加原版 re-noise 回调，禁止 native/Turbo 降级。首条仍只接受 FL2VA 基座上的 T2VA、864×480/124f；不是 FL2VA 有参考模式，更不是 Ref2VA。已过源码、AST、测试，未在真卡运行此启动器。
- **HyperFlow Flash** ([#23](https://github.com/lvyufeng/h3-910a/issues/23#issuecomment-7296263255))：ts-58 物理卡 2/3 真 HCCL。首跑输入串错 `5120`/`16`，第二次 HCCL 接收 noncontiguous，修正后完成真实 3 投影。AdaLN split：1 all-reduce，差 110,237/774,144，max `.001953125`；low-rank Q：1 reduce + 1 gather，真实 rank743/pad768 精确，单纯 padding 0 差，sharding/reduction 32,438/57,344 值差 max `.015625`。replica 2/43,008 跨 rank 差、max `.00390625`，严格 gate 未通过。不是完整 NPU TP 或服务。聚合 SHA `c8a10fa2af7b621806e5bbcfa28ba48a39687f013c9a45fc6c257ce1008266c3`。
- **FastH3 V2** ([#26](https://github.com/lvyufeng/h3-910a/issues/26#issuecomment-7296460832))：全部 16/16 发布物（14 shards），70,099,653,385 B；14 headers 分毫一致覆盖 688 BF16 tensors（70,099,502,592 payload B），50 个真 learned gate `[7168,5376]`。对读 [65 组件源发布身份](../artifacts/deploy/variants/fastvideo/release_metadata/component-identities-323.json)：encoder 23、processor 7、tokenizer 4、VAE 18+13 exact source IDs 等同，官方 VAE loader 仍需独立绑定其兼容 revision，不伪造 provenance。新 [有预算的稀疏/gate 原型](../artifacts/deploy/variants/fastvideo/vsa_910a_stream_candidate.py) 修正 2D chunk 的 key 轴与零次数计数测试后 43/43 CPU Torch；新增 ts-58 D128 `[1,640,2,128]` 真 910A 两路径，均 425,984 选中语义 pairs + 200 all-pool gate cells。相对独立 FP64 最大差 gather `4.181547e-5`/stream `3.537389e-5`；两候选 73,479 Half 字互异。观察到 allocator peaks 5,733,376/3,311,104 B（含 operands，非模型显存），冷编译墙钟 185.671/29.022 s，**不是速度对比**。无生产 provider/大形状/模型 NFE。
- **Larry** ([#28](https://github.com/lvyufeng/h3-910a/issues/28#issuecomment-7296508068))：六次轨迹桥保留 259 hooks 的门、原 sampler 双时钟与强度，真实 910A `torch.Generator` 已测试三种设备表示读取相同 Half values；video seed116 / audio seed117 在各自小外形重跑逐字相同。并不与 CUDA 上游 BF16 RNG 等价；全 hooks/生成仍未发生。
