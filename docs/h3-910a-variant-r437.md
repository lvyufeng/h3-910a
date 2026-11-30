# 候选部署记录 · 2026-12-01

本轮按用户要求将首、二批选定版本拆成 [8 个独立部署交付项](h3-910a-variant-deployments.md)。父 [#21](https://github.com/lvyufeng/h3-910a/issues/21)，子 #22–#28，均未通过真实成片验收；现网两个已有档位保持不动。

## 两台私有运行时已可运行

- 经用户明确允许，从 ts-87 **只读、每路限速 8 MiB/s、直接至 ts-58/88** 复制 ARM Python 包、Omni 源码、FA 编译文件。首段 **4,201,658,119 B / 62,420 条**逐文件复核，两机清单 SHA 均为 `c6b2f047aa81854de20e756916ca0d4ed7598613c766d740485b7689108c85d2`。无生产权重、用户数据、会话、配置变更、卡占用或服务重启；只导入测试机私有副本。
- 首轮传输发送端 ACK 超时，但接收端独立 SHA 通过；过宽过滤误遗漏 `transformers/models` 等纯代码目录，补发 **82,776,651 B / 5,223 条**，读回核验后合入各自私有树。CANN 启动缺 `decorator`，补齐同版私有依赖；本机 CPython 缺 `_lzma`，用锁定 5.2.4 API headers 与系统现有 `liblzma.so.5` 仅编私有扩展。双机 **Python 3.12.16 / Torch 2.10.0 / torch_npu 2.10.0.post7 / vLLM 0.30.0 / Omni 0.30.0+npu** 及实际 MiniMaxH3 pipeline import 均通过，真实 Torch NPU 半精度 `32×64×32` 矩阵的 1,024 值均为预期值。私有 Omni CLI 的参数已按实际 `--omni --help=all` 核对。
- 私有 FA 路径补丁输出 SHA `f4252782f5e0b7c059e8466495d4f85986b8e8df6d87ba4efa6d8ccfffc3fbb1`；[严格请求与采样守卫](../artifacts/deploy/variants/common/patch_private_omni.py)只改经过 SHA 核对的候选副本，[启动](../runtime/serve_h3_variant.sh)仅绑定独立 loopback，不继承旧的 DLO 或 offload，不注册生产。一个 `GET /models` 或服务 import 不计出片。

## 真实硬件边界与进展

- **Turbo**：两种制品经过 SHA 和真实 13-shard 映射。v1.0 312 对 rank 128 无 scalar，文件头 `alpha=128`；v1.2 312×128 加 51×16 均按本对 alpha。ts-88 特定真实切片做 Torch NPU GEMM，Q/K/V、fc1、两处 AdaLN 合计六类，均非零且 `max_abs=0` 对 CPU FP16 参考。**完整 Q 权重不一样**：在真 910A、同 32 行合成输入、全 `[7168,5376]` 投影，合并再舍入 vs 动态两次低秩乘加，`109484/229376` Half 字不同；最大绝对差 `0.001953125`，平均 `0.0001034452944`，动态低秩项最大 `0.0040130615`。保留候选算术，不认定等价，不注册。ts-134 两个整量合并在限时内分别形成 8/13 和 7/13 个长度完整分片；未发布、未加载。选择进一步做原动态绑定，不需要用它替换 native，也不允许将来把 compose 差异当已批准。
- **Pika**：已实际执行 ts-58 的 Torch NPU 六次**合成生成器**、十次重新加噪抽样（FP32 latent、真实适配器 Q 切片）。真实 FL2VA packed 行构造已接到独立 callable；还需连接全 DiT 和 encoder/VAE。Ref2VA adapter 下载机 SHA 校验完成，不能由 FL2VA 同义替代。
- **HyperFlow**：修复 Torch 文本投影／refiner 轴及 real header 的 BF16/F32 类型名。CPU Torch 46 项、通过 45，1 项不适用于已有 Torch 的缺依赖分支；音画两头小模型实际 forward 正常。改用无缓存的明确 download URL 后，完整未量化 release 10 对象 / 6 权重分片 **27,434,006,780 B** 已 SHA 核验；真 header 与 Torch 预期 **708/708**，692 BF16 + 16 FP32、102 低秩模块、无 shape/key/dtype 差异。还没执行完整 NPU checkpoint、TP、E2E。
- **第二批**：[FastH3 V2](../artifacts/deploy/variants/fastvideo/README.md)固定八次前向与 VSA 80%/tile64；训练 gate/算子未通过，明确拒绝稠密替代。[社区档](../artifacts/deploy/variants/community/README.md)已实现适配器／整 checkpoint 流式准备候选，Larry `5f3a626c`… 在 ts-134 完整 SHA、Singularity 文件继续按固定 SHA 下载，未开始改格式。本轮不把别的 Ref2VA 文章或视频代作实证。

## 收尾与续跑

- FL2VA 基础权重由 ts-134 直发两台，完整树应为 81 个对象／144,051,182,625 B。首轮验证器错误排除了两个锁定的 `video_vae/source` 文件，随后改为明确允许这两个路径、按 Range 恢复。期限内两机各 **22 个完整 SHA 对象／116,393,982,696 B**，另各 5 个 partial；无整树回执，不加载。保留所有匹配过的对象，后续只取剩余，不跨越验收门。
- HyperFlow 六片＋config/index、Pika Ref2VA adapter、Larry adapter 已**直接**同步到 ts-58 并逐对象重验 SHA。Pika CPU 真 Torch 的打包测试补上导入返回值与视频外部轴、参考图 batch 轴，T2VA/首帧条件分别 15,411／15,816 rows，各 6 次合成模型回调／10 次再加噪，未调用真实 DiT。
- 本地各套件合计 701 项（其中 18 项依赖本机没有的 Torch，记跳过），既有 22 项服务回归通过。CPU Torch另实际补测 Turbo compose（33 项通过）和 HyperFlow（46 项、1 项仅在无 Torch 时适用）。本轮没有服务级启动成功或新成片，5/10 秒和并发仍待实测。

- [部署回执工具](../tests/video_variants/README.md)核对真实模型/总前向、拓扑、工作目录内生成的完整 MP4 与音轨、局部置换和保留性。结构上 `acceptable` 不等于独立验证；不可把切片、伪造哈希、合成模块或 replay 记为 deploy。
- 若使用 [源码复制](../artifacts/deploy/variants/common/runtime_send.py) / [接收器](../artifacts/deploy/variants/common/runtime_receive.py)，需要当前用户已授权名单、源只读/限速、临时凭证与两侧 SHA回执；只有控制信息可以经过工作站。不要读取现网用户文件、重用短效密钥或授权其他主机。后续具备全量模型后，用 [只提交一次的客户端](../runtime/smoke_h3_variant.py)把完整样片保存在同一私有主机，保留异步 job ID，响应不明不重复 POST。
