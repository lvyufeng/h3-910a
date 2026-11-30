# 910A 加速档 · 并行开发与复核

本阶段跟踪 [#21](https://github.com/lvyufeng/h3-910a/issues/21)。[选型计划](h3-910a-variant-roadmap.md)没有因为目前的 loader 更改；这些目录是开发候选，**不是可用的新增 OpenDirector 模型**。当前两档服务、原模型精度和验收条件均不改。最新见[八项独立部署状态](h3-910a-variant-deployments.md)和[私有运行时与真权重完整投影实测](h3-910a-variant-r437.md)。

## 可用的阶段产物

| 并行工作线 | 已交付 | 下一道门（不是通过结论） |
| --- | --- | --- |
| [#22 · LightX2V Turbo 4 步 v1.0／8 步 v1.2](https://github.com/lvyufeng/h3-910a/issues/22) | [制品 SHA／LoRA rank 和 alpha、AdaLN、请求契约与只读合并审计](../artifacts/deploy/variants/lightx2v/README.md) | 用经核实的服务器权重捕获真实 key/shape 与映射；针对 8 步实证 51 对 rank-16 AdaLN。接入隔离的 resident runtime 时必须证明适配器实际激活；禁止旧 DLO 启动器、误用 9198 或 adapter 未生效的 4/8 步请求。 |
| [#23 · HyperFlow H3 Flash 14B FL2VA](https://github.com/lvyufeng/h3-910a/issues/23) | [发布版 4/6/8 步双时间条件与约束](../artifacts/deploy/variants/hyperflow/README.md)，以六步为首个候选，离线合成核对 | 先把真实六片未量化权重的 dtype、shape 和低秩切分接到实际 `diffusers`/Omni 前向，再测 8 卡、4 卡、双 4 卡；离线分片大小不是 HBM 峰值。 |
| [#24 · Pika H3 Flex 原版六步](https://github.com/lvyufeng/h3-910a/issues/24) | [双分区 manifest、renoise 循环与接入协议](../artifacts/deploy/variants/pika/README.md)；FL2VA 原配方 BF16 conditioning、Ref2VA 原配方 FP32，不混用 | 首验 FL2VA 的本地 base+adapter SHA 与 910A FP16 数值，接实机分片；再做 Ref2VA 单图。CPU 合成结果未验证画面、声音或 TP。 |
| [#25 · 共用评测](https://github.com/lvyufeng/h3-910a/issues/25) | [离线回执、盲评、预算矩阵及统计](../tests/video_variants/README.md) | 记录真实请求和阶段区间，不用“接收多个 job”冒充并行。不经 Mac 搬运媒体；实际时间、P95、HBM、出片率和质量验收仍待跑。 |

共同确认的两个重要复核结论：

- Turbo 初版在评审中拒绝：历史入口会启用 DLO，且不带请求级 adapter 时不能证明 LoRA 生效。当前只读预检，不起服务；未确认映射、精度和采样规则前，写模型的 `--apply` 被硬禁用。
- HyperFlow 早期线性 sigma 推测已撤回，采用发布者源码中的**非均匀时间网格**，参考与音轨按各自模式构造时间对；以 [HyperFlow 源码的固定 revision](https://github.com/Video-Rebirth/hyperflow-h3-flash/tree/dc67ea77de7795a570a41f98dc97e48f66a5828b)作为参考，不拿 H3 原生线性时间步作替代。

## 实机起点与约束

- 两台真 910A、每台 8×32 GiB 已经通过纯只读盘点；驱动兼容性按真机 `npu-smi info` 与 board ID `0x02` 认定。获准从 dormant 池做**临时、隔离**测试，不改 Jenkins、共享 SDK、系统 Python 或现网。两台初始只找到系统 Python 3.7.5、CANN 9.2.0 和基本 TBE 模块，**没有验证可用的 PyTorch/Omni 运行时**。使用各自主机的持久存储，不把权重写进 `/tmp` 的 tmpfs。
- [工具链脚本](../artifacts/deploy/variants/common/bootstrap_npu_probe.sh)只在新的私有目录构建 Python/Torch 探针环境；下载和安装包均在服务器完成。公网预构建 Python 归档在该网络过慢，改为核对发布者 SHA-256 后在两机分别编译源码；如速度仍受限，保留校验前的中间文件并停止，不换到客户端中转。
- [FP16/HCCL 探针](../runtime/check_h3_variant_host.sh)是 **合成算子**校验，只有获准且 lease 有效、设备空闲时使用。它不证明 Qwen、DiT 或 VAE 可常驻，也不代表时延或画质达标。模型路线后续仍要建立独立源码环境及 TP 证据。
- 用户指定的 4090 下载机仅作 staging。由服务器端 [权重准备工具](../artifacts/deploy/variants/common/stage_releases.py)读取精确 revision、按 LFS SHA-256 / Git blob 检查发布；传给 910A 要通过可信直连，失败不得回落经 Mac，未校验的 `.partial` 不可加载。原有已验证 MiniMax H3 `0919fb68…` FL2VA 缓存与 Pika 固定的 `42ed227e…` **81/81 对应 Hub blob/LFS ID 与长度相同**（在下载机比对树及现有文件大小）；这是可复用的依据，不替代在目标私有目录再次核验完整内容。该比对只覆盖 FL2VA，不推断 Ref2VA。Pika 官方 `ca45d99f…` 和 CLI 声明的 `0ddf55ad…` 中，两个适配器和两个分区 manifest 的 blob/LFS ID 与长度均一致；不据此推断其余文件一致。

### 2026-11-30 阶段回执

- **ts-58 / ts-88：**两机单卡原生 ACL INT32 H2D/D2H 逐值一致，各自 **8/8 rank** 原生 HCCL INT32 固定长度 AllReduce/AllGather 通过；随后两机各自同时启动 `0–3` / `4–7` 两进程、分开 HCCL socket port range，每组 **4/4 rank** 均通过。这是通信 API 冒烟，不是模型 TP、吞吐或浮点性能。首次 `HcclCommInitAll` 返回 15（调用线程没有设备 context）；绑定后返回 1（`HCCL_CONNECT_TIMEOUT=50` 低于该 CANN 下限 120）。修正两处后通过，无共享配置改动。
- **ts-134：**LightX2V **8 步 v1.2** 原始 Diffusers 制品 **1,543,291,302 B**，全文件 SHA-256 `4c94278f9207209c193efd489e89c992d225e3fb3986c3658cf992c1e51f7b39` 校验通过；**312 对 rank-128 / alpha 128**，另有 **51 对 rank-16 / alpha 16**（`transformer_blocks.0..49.adaln_proj.linear` 与 `norm_out.linear`）。只读出结构与 alpha，不载入服务。4 步与 Pika 两分区下载在 30 分钟上限内未完成，保留明确标注的 partial；HyperFlow 树请求遇 HTTP 429 未落盘。
- **尚未就绪：**两台 NPU 的独立 PyTorch/Omni 环境未搭完；源码包和 ARM Torch wheels 下载超过本轮上限。两 NPU 到 staging 的内网 TCP 连通，尚未建成经验证的私有文件传输通路。没有做模型前向、出片、5/10 秒计时或质量验收。已核对相关临时进程归零并释放本轮三台 lease；下载机上有效权重与未完成的私有中间文件保留给下轮，不占用设备。

### 2026-12-01 阶段回执：真实制品／切片，不是整模

- **服务器直传实证**：下载机 `ts-134` 的两个完整 adapters 经尾网 TLS **直接**传到 `ts-88`（LightX2V v1.2，1,543,291,302 B，SHA-256 `4c94278f`…）和 `ts-58`（Pika FL2VA，2,767,274,120 B，`8ed6115d`…），目标文件逐一重验。首轮证书因服务器时钟相差约 9–10 小时被正常拒绝；换用适合各机时钟的临时证书，**保留** TLS 验证、证书指纹、只允许确切两台 peer IP、短效鉴权和文件清单。仅证书和临时鉴权的控制信息经过控制端；完整权重和测试切片不经 Mac。复用 [peer 服务](../artifacts/deploy/variants/common/peer_stage_server.py) / [目标拉取](../artifacts/deploy/variants/common/peer_stage_pull.py)，用已核准的服务器与短时限定对象，不能以此开放公网。
- **Turbo v1.2**：用服务器上的完整真实制品、13 个原生 FL2VA transformer shard header 审计，363 对 A/B 与 363 个 scalar alpha 全过；计划精确映射到 259 个 base 权重（52 个 QKV、52 个 fc1），无遗漏或 FP32 岛混用。原生 shard 保存每个 head 的 Q/K/V 三段，运行时才排列为 `[Q全,K全,V全]`；离线写入不能按连续三大段。六组真实切片在 CPU 参考环境的两次 FP16 GEMM 与 FP32 累加后逐次截回 FP16 的预期一致。生产合并／运行时注入未解锁；新增显式请求守卫，且拒绝用 `extra_params` 覆盖 model、步数、LoRA 等控制项。
- **真 910A 数值门**：使用 [SDK 专用探针](../artifacts/deploy/variants/common/native_adapter_mm.cpp)和[限定输入构造](../artifacts/deploy/variants/common/make_acl_adapter_fixture.py)，两机同轮各用第 0 卡、在设备上做两次真实 FP16 `aclnnMm`。`ts-88` 的 Turbo rank-16 block0 AdaLN 切片，`ts-58` 的 Pika rank-128 block0 Q 切片，和各自 CPU 预期 **2,048/2,048 个 Half 字全部相同（max_abs=0）**；一次 cold 两次 MM 的 ACL 调用墙钟分别 0.592 s / 0.652 s（含该形状首建和同步）。不当作 DiT 时间、8/6 步执行或出片速度；不据此放行整模精度。
- **Pika**：新的张量接线明确 FP32 latent 轨迹、随机流和受约束的输入行序；在下载机 CPU Torch 上用真实 LoRA 切片构造的合成 generator，**6 次调用、10 次重新加噪抽样**，形状和浮点全过；尚未接完整 packed DiT/参考编解码，未真机跑 6 次模型前向。
- **HyperFlow**：新增可执行的独立 CPU 小模型参考，验证 AdaLN 双时间、因子乘法、分块、剪枝 identity、SwiGLU 与精度边界；实查锁定未量化 release 的前三片完成校验并验证了未补齐至 64 的 BF16 `.down/.up` 实例（如 rank 670）。后三片/整树未完成，本轮续传遇上游 403，不加载不完整权重。
- **软件与运行时**：两台私有 Python 3.12.16 已编译，Torch 2.10.0/torch_npu 2.10.0.post7 ARM wheels 已对 SHA。CANN 部分用 SDK 跑通，但完整 Torch/Omni 依赖还未装齐（外部依赖镜像超时）；不改共享 SDK、无生产服务、无 CPU 权重 offload。Turbo 4 步完整制品已留 ts-134；Pika FL2VA 已就绪，Ref2VA 暂存未完成。**453 项候选／评测回归和 22 项既有回归通过**。合成和部分实机证据带独立标识，评测器不会用它们晋升真实吞吐/盲评。整模 480p 首条与 5/10 秒矩阵都**没有实测**。两机相关进程归零，临时传输服务与会话凭证清理，三台 lease 释放；保留校验过的制品供后续重领使用。

## 复现本地软件验证

从仓库根目录，用含 NumPy 的 Python 运行：

```bash
python3 -B -m unittest discover -s artifacts/deploy/variants/common
python3 -B -m unittest discover -s artifacts/deploy/variants/lightx2v/tests
python3 -B -m unittest discover -s artifacts/deploy/variants/hyperflow
python3 -B -m unittest discover -s artifacts/deploy/variants/pika/tests
python3 -B -m unittest discover -s tests/video_variants -t . -p 'test_*.py'
```

阶段性合成验证合格不代表第二波已启动，也不代表首批已上线；[5／10 秒实时表](video-benchmarks.md)不填候选的虚构数字。下一轮按 [#21 的时间线](https://github.com/lvyufeng/h3-910a/issues/21)接着做：真实权重 headers → 私有 runtime 及步表 → rank 间一致性和 480p 5 秒出片 → 10 秒和 768p → 同卡预算的并发与盲评。
