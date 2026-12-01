# 每个选定版本的独立部署状态

[部署主任务 #21](https://github.com/lvyufeng/h3-910a/issues/21) · [项目 #10](https://github.com/users/lvyufeng/projects/10) · [选型范围](h3-910a-variant-roadmap.md)

选中的首、二批都保留；以下是部署执行单，不是新的选型，也不是生产模型列表。每个 ID 分开追踪；Pika 的两个分区不互相替代。现有 `minimax-h3`、`minimax-h3-fasth3` 继续原样运行。备选挑战者与量化衍生版本不自动混入这八个交付项。

| 模型 / Issue | 当前最接近上线的一步 | 下一项必须观察到的证据 |
| --- | --- | --- |
| `minimax-h3-turbo-fl2va-4-v10` [#22](https://github.com/lvyufeng/h3-910a/issues/22) | **首条有声**：真 910A TP8，312 个 targets、实际 4 NFE；864×480/124f/24 fps、AAC stereo。两次热态 152.73 / 71.99 s；同 seed 最早分歧已在文本条件观测到。 | 定位文本编码层，隔离固定条件后的 DiT/VAE 重复性；再测参考和完整时延/并发矩阵。 |
| `minimax-h3-turbo-fl2va-8-v12` [#22](https://github.com/lvyufeng/h3-910a/issues/22) | **首条有声**：真 910A TP8，363 个 targets、实际 8 NFE，同样片规格；两次热态 174.14 / 94.22 s，解码重复不完全。 | 单独定位首处分歧，再补两分辨率／片长、参考模式和并发；不以离线合并替代。 |
| `hyperflow-h3-flash-fl2va-6` [#23](https://github.com/lvyufeng/h3-910a/issues/23) | 实际单卡全 DiT 合成行；同机两张 910A 验证了真实 HCCL 三投影与 rank padding 重建，精度门未过。 | 定位 `context_embedder` 和低秩 reduction 误差，验证完整 TP、双时钟六次前向、VAE 与双副本。 |
| `pika-h3-flex-fl2va-6` [#24](https://github.com/lvyufeng/h3-910a/issues/24) | 真 910A 原生 manager 首个 QKV 三独立 factors，匹配算子和 restore **344,064/344,064**；原 F32→Half 不等同。 | 原版 re-noise 接入真正 encoder/完整 312 manager slots/DiT/双 VAE，保持 FP32 latent，实跑六次。 |
| `pika-h3-flex-ref2va-6` [#24](https://github.com/lvyufeng/h3-910a/issues/24) | 官方 Ref2VA 81/81 到 910A；独立 adapter 全 SHA、624 F32；角色、掩码和位置有独立 oracle。 | 绑定独立 `transformer_ref`，验证参考生产者排序及实际 FP32 条件，先单图真实六次，再多参考。 |
| FastH3 V2 8-step T2VA [#26](https://github.com/lvyufeng/h3-910a/issues/26) | 14 官方 shards 已全验，50 真 gate；D128 真实 910A 小形状选中/流式 sparse+gate 两路径。 | 真实大形状、绑定原版 VSA 与官方组件/50 层、8 NFE；不换 Omni PDD-8 或稠密 fallback。 |
| `minimax-h3-singularity-v2-ref2va` [#27](https://github.com/lvyufeng/h3-910a/issues/27) | 535 tensors 逐字审计，13 片直达真 910A；TP2 resident OOM、TP8/USP1 独立八 rank 就绪，首个 Ref2VA 原图接线的 layout 已同机修复。 | 真实 50 次前向/完整参考有声 480p、视觉对齐与质量；将 50 视为 native 候选而非作者要求。 |
| `minimax-h3-larry-v4-600-ema-fl2va` [#28](https://github.com/lvyufeng/h3-910a/issues/28) | 真实 QKV activation bypass 单层逐字 exact；真卡小形状两路 seed RNG 重复；私有 branch/sampler ABI 守卫。 | 真 259 个活 hooks、各 TP ranks/HBM 与精确六次 NFE/双 VAE 音画。 |

已取得 **2/8 首条 480p 有声样片**。两个 Turbo 同输入、同进程暖机重复的像素与 PCM 仍不同，不能认定精度/质量或量产门通过。

## 什么算达到“可部署”

1. **能从零启动**：锁定全权重或完整派生树、发布源码、FP16／FP32 规则、运行时和并行。获得同代获准主机的 live lease；专用进程与独立端口，运行期无 CPU 权重卸载，无默认 native 或相邻候选回落。标签仅在就绪后给接入方。
2. **按选定模型完整执行**：用回执记录实际 DiT 前向、模态、卡和 HCCS 分组，不只记录请求参数。先最小合法 480p/5 秒样片，持久保存于获准服务器；至少可解码 H.264/音轨并检查分辨率、帧数、24 fps 和立体声。随后匹配 480/768 各 5/10 秒；用 [deploy-check](../tests/video_variants/README.md) 结构核对，人工/操作者证实现场。纯 hash、自报租约或一个 200 不算实测。
3. **没有偷换算法**：原 LoRA 实际激活或显式经过精度批准的新合并派生，角色／动作／对白/声音有参考；快档务必实际使用选定的 sampler 与 NFE，FastH3 V2 稀疏训练对应实现不降级为稠密。材料齐备后再做盲评、时延和同卡吞吐，不把微基准贴到产品表。

试验入口：[Turbo 隔离启动](../runtime/serve_h3_variant.sh)、[Turbo 单次提交客户端](../runtime/smoke_h3_variant.py)、[Singularity 独立启动](../runtime/serve_singularity_variant.sh)与[Ref2VA 单图客户端](../runtime/smoke_singularity_variant.py)。证据见 [R323 现场回执](h3-910a-variant-r323.md) 和 [R322 实际音画/时延](h3-910a-variant-r322.md)。禁止在已有生产端口或共享现网代码上试。
