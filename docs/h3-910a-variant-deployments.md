# 每个选定版本的独立部署状态

[部署主任务 #21](https://github.com/lvyufeng/h3-910a/issues/21) · [项目 #10](https://github.com/users/lvyufeng/projects/10) · [选型范围](h3-910a-variant-roadmap.md)

选中的首、二批都保留；以下是部署执行单，不是新的选型，也不是生产模型列表。每个 ID 分开追踪；Pika 的两个分区不互相替代。现有 `minimax-h3`、`minimax-h3-fasth3` 继续原样运行。备选挑战者与量化衍生版本不自动混入这八个交付项。

| 模型 / Issue | 当前最接近上线的一步 | 下一项必须观察到的证据 |
| --- | --- | --- |
| `minimax-h3-turbo-fl2va-4-v10` [#22](https://github.com/lvyufeng/h3-910a/issues/22) | **首条有声**：真 910A TP8 绑定全部 312 targets、实际 4 NFE；864×480，124 帧／24 fps，非静音 AAC stereo。 | 同进程热态、数值和画质重复验证，再补 5/10 秒两分辨率、参考模式与并发。 |
| `minimax-h3-turbo-fl2va-8-v12` [#22](https://github.com/lvyufeng/h3-910a/issues/22) | **首条有声**：真 910A TP8 绑定全部 363 targets、实际 8 NFE；864×480，124 帧／24 fps，非静音 AAC stereo。 | 同进程热态、数值和画质重复验证，再补两分辨率／片长、参考模式和并发；不以离线合并替代。 |
| `hyperflow-h3-flash-fl2va-6` [#23](https://github.com/lvyufeng/h3-910a/issues/23) | 真实完整 checkpoint 已单卡执行全部 DiT 与音画双头；128 合成行数值复测**不一致**。 | 先定位并解决 `context_embedder` 起始差异、与发布版双时间数值对照，再上实际 TP/npu attention 和全六步/VAE。首条后再验 4 卡／双副本。 |
| `pika-h3-flex-fl2va-6` [#24](https://github.com/lvyufeng/h3-910a/issues/24) | 完整 LoRA 已到 910A；真实张量 RNG 和 6/10 调用 smoke（合成模型），pinned FL2VA packing 已接成实际 callable。 | 把相同布局接入真实 encoder/adapter/DiT/双 VAE，保持 FP32 latent、算术与模态，实际跑六步。 |
| `pika-h3-flex-ref2va-6` [#24](https://github.com/lvyufeng/h3-910a/issues/24) | 官方 Ref2VA 81/81 到两台 910A；参考角色、音画掩码和位置已有独立 oracle。 | 绑定对应 `transformer_ref`、验证参考生产者排序和实际 FP32 条件行，先单图真实六步，再多参考。 |
| FastH3 V2 8-step T2VA [#26](https://github.com/lvyufeng/h3-910a/issues/26) | 固定 8 NFE、10/3、VSA 0.8/tile64；分头 scorer、稀疏核心和训练 gate 已通过 CPU Torch 小形状验证。 | 在 910A 实测诊断原型，完成生产形状稀疏内核及质量对照；不用 Omni PDD-8 或稠密 fallback。 |
| `minimax-h3-singularity-v2-ref2va` [#27](https://github.com/lvyufeng/h3-910a/issues/27) | 指定下载机已完成 66.28 GB native FP16/F32 13 分片转换，专用 Ref2VA 预检；官方 Ref2VA 已到两台。 | 独立 535 张量读回核验后直传转换 trunk，按独立参考任务与原生 50 步候选出片；不套 Turbo。 |
| `minimax-h3-larry-v4-600-ema-fl2va` [#28](https://github.com/lvyufeng/h3-910a/issues/28) | 原作者推荐动态 activation-bypass 已用真实 QKV 完整权重在 910A 验证，344,064 个值与对应 FP16 算式逐字一致；独立 259 对，6 步、12/3。 | 证明全 259 个实际 hits、全部 TP ranks 和 resident HBM；实际 6 NFE 与音画。 |

已取得 **2/8 首条 480p 有声样片**。两个 Turbo 同输入、同进程暖机重复的像素与 PCM 仍不同，不能认定精度/质量或量产门通过。

## 什么算达到“可部署”

1. **能从零启动**：锁定全权重或完整派生树、发布源码、FP16／FP32 规则、运行时和并行。获得同代获准主机的 live lease；专用进程与独立端口，运行期无 CPU 权重卸载，无默认 native 或相邻候选回落。标签仅在就绪后给接入方。
2. **按选定模型完整执行**：用回执记录实际 DiT 前向、模态、卡和 HCCS 分组，不只记录请求参数。先最小合法 480p/5 秒样片，持久保存于获准服务器；至少可解码 H.264/音轨并检查分辨率、帧数、24 fps 和立体声。随后匹配 480/768 各 5/10 秒；用 [deploy-check](../tests/video_variants/README.md) 结构核对，人工/操作者证实现场。纯 hash、自报租约或一个 200 不算实测。
3. **没有偷换算法**：原 LoRA 实际激活或显式经过精度批准的新合并派生，角色／动作／对白/声音有参考；快档务必实际使用选定的 sampler 与 NFE，FastH3 V2 稀疏训练对应实现不降级为稠密。材料齐备后再做盲评、时延和同卡吞吐，不把微基准贴到产品表。

工程入口：[隔离候选启动](../runtime/serve_h3_variant.sh)、[服务器只提交一次的 MP4 冒烟客户端](../runtime/smoke_h3_variant.py)、[最新现场回执](h3-910a-variant-r322.md)。候选启动入口支持锁定的 Turbo 动态 LoRA，离线合并仍是显式试验模式；其他项继续单独实现。禁止在已有生产端口或共享现网代码上试。
