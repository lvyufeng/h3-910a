# 每个选定版本的独立部署状态

[部署主任务 #21](https://github.com/lvyufeng/h3-910a/issues/21) · [项目 #10](https://github.com/users/lvyufeng/projects/10) · [选型范围](h3-910a-variant-roadmap.md)

选中的首、二批都保留；以下是部署执行单，不是新的选型，也不是生产模型列表。每个 ID 分开追踪；Pika 的两个分区不互相替代。现有 `minimax-h3`、`minimax-h3-fasth3` 继续原样运行。备选挑战者与量化衍生版本不自动混入这八个交付项。

| 模型 / Issue | 当前最接近上线的一步 | 下一项必须观察到的证据 |
| --- | --- | --- |
| `minimax-h3-turbo-fl2va-4-v10` [#22](https://github.com/lvyufeng/h3-910a/issues/22) | 权重全 SHA；真实 312 对 rank128、无逐对 alpha，使用其 metadata 128；独立双时钟 6/3、4 次前向。 | 910A 真实 adapter 激活、全 pipeline 4 NFE，先出有声 480p 5 s；组合权重不默认为与动态 LoRA 等价。 |
| `minimax-h3-turbo-fl2va-8-v12` [#22](https://github.com/lvyufeng/h3-910a/issues/22) | 真 910A 动态 LoRA 八卡全部绑齐、独立服务就绪；480p 5 s 首请求只观察到 1/8，600 s RPC 超时，无片。 | 已知形状预编译、独立测每步、跑完实际 8 NFE，再验有声输出与精度；不用离线权重合并替代。 |
| `hyperflow-h3-flash-fl2va-6` [#23](https://github.com/lvyufeng/h3-910a/issues/23) | 真实完整 checkpoint 已单卡执行全部 DiT 与音画双头；128 合成行数值复测**不一致**。 | 先定位并解决 `context_embedder` 起始差异、与发布版双时间数值对照，再上实际 TP/npu attention 和全六步/VAE。首条后再验 4 卡／双副本。 |
| `pika-h3-flex-fl2va-6` [#24](https://github.com/lvyufeng/h3-910a/issues/24) | 完整 LoRA 已到 910A；真实张量 RNG 和 6/10 调用 smoke（合成模型），pinned FL2VA packing 已接成实际 callable。 | 把相同布局接入真实 encoder/adapter/DiT/双 VAE，保持 FP32 latent、算术与模态，实际跑六步。 |
| `pika-h3-flex-ref2va-6` [#24](https://github.com/lvyufeng/h3-910a/issues/24) | 原始 adapter 和官方 Ref2VA 81 对象在指定下载机已完整校验，未代用 FL2VA。 | 直传对应 `transformer_ref`，接入 FP32 条件行与真实六步；先测单图，再测多参考。 |
| FastH3 V2 8-step T2VA [#26](https://github.com/lvyufeng/h3-910a/issues/26) | 固定 8 NFE、10/3、VSA 0.8/tile64；上游完整 scorer/gate 数学经 CPU replay 验证。 | 编译真实 910A VSA，保留训练 gate 的全块残差并做数值对照；不用 Omni PDD-8 或稠密 FA 冒充。 |
| `minimax-h3-singularity-v2-ref2va` [#27](https://github.com/lvyufeng/h3-910a/issues/27) | 下载机已完整验证 66.28 GB 发布版（535 张量／13 FP32）和独立 Ref2VA 官方基础树。 | 保持 13 个 FP32 岛的 native 全分片转换、往 910A 直传和独立音画验证。 |
| `minimax-h3-larry-v4-600-ema-fl2va` [#28](https://github.com/lvyufeng/h3-910a/issues/28) | 原作者推荐动态 activation-bypass 已用真实 QKV 完整权重在 910A 验证，344,064 个值与对应 FP16 算式逐字一致；独立 259 对，6 步、12/3。 | 证明全 259 个实际 hits、全部 TP ranks 和 resident HBM；实际 6 NFE 与音画。 |

## 什么算达到“可部署”

1. **能从零启动**：锁定全权重或完整派生树、发布源码、FP16／FP32 规则、运行时和并行。获得同代获准主机的 live lease；专用进程与独立端口，运行期无 CPU 权重卸载，无默认 native 或相邻候选回落。标签仅在就绪后给接入方。
2. **按选定模型完整执行**：用回执记录实际 DiT 前向、模态、卡和 HCCS 分组，不只记录请求参数。先最小合法 480p/5 秒样片，持久保存于获准服务器；至少可解码 H.264/音轨并检查分辨率、帧数、24 fps 和立体声。随后匹配 480/768 各 5/10 秒；用 [deploy-check](../tests/video_variants/README.md) 结构核对，人工/操作者证实现场。纯 hash、自报租约或一个 200 不算实测。
3. **没有偷换算法**：原 LoRA 实际激活或显式经过精度批准的新合并派生，角色／动作／对白/声音有参考；快档务必实际使用选定的 sampler 与 NFE，FastH3 V2 稀疏训练对应实现不降级为稠密。材料齐备后再做盲评、时延和同卡吞吐，不把微基准贴到产品表。

工程入口：[隔离候选启动](../runtime/serve_h3_variant.sh)、[服务器只提交一次的 MP4 冒烟客户端](../runtime/smoke_h3_variant.py)、[现场执行回执](h3-910a-variant-r321.md)。候选启动入口支持锁定的 Turbo 动态 LoRA，离线合并仍是显式试验模式；其他项继续单独实现。禁止在已有生产端口或共享现网代码上试。
