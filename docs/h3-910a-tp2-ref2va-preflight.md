# HyperFlow TP2 数值诊断与 Singularity 单图请求复验

[主任务 #21](https://github.com/lvyufeng/h3-910a/issues/21) · [八项部署矩阵](h3-910a-variant-deployments.md) · 2026-12-02（北京时间）

从 `6c3987f` 续接。仅做本地 CPU 对照与独立诊断/客户端预检；未执行 NPU、权重、参考图编码、VAE 或媒体任务。**4/8 真 910A 有声结构冒烟、0/8 完整生产验收不变**，过去的 864×480／124 帧没有改填成 deploy-check 的 832×480。

## HyperFlow #23：同形状拆分半精度舍入

[实验登记](https://github.com/lvyufeng/h3-910a/issues/23#issuecomment-7346678101)；[R323 原始真 TP2 结果](https://github.com/lvyufeng/h3-910a/issues/23#issuecomment-7296263255)用真 910A 同岛物理卡 2/3。固定 [FL2VA BF16 发布](https://huggingface.co/VideoRebirthAI/hyperflow-h3-flash/tree/6834923e1a9ca4d15a2349a622b6677bea1404cb/fl2va_bf16) `6834923e1a9ca4d15a2349a622b6677bea1404cb`，发布源码 `dc67ea77de7795a570a41f98dc97e48f66a5828b`。只读取公开 [文件树元数据](https://huggingface.co/api/models/VideoRebirthAI/hyperflow-h3-flash/tree/6834923e1a9ca4d15a2349a622b6677bea1404cb/fl2va_bf16?recursive=true&expand=false) 和两个已核 Git blob 的小文件，确认探针所选的六个权重／bias 张量均索引到首 shard（5,365,163,944 B，LFS SHA `2ecbdc09128a86d2764478e1aeea4551bb97b418370cfdc58fd61273d814ba9b`，**未下载或现场重核**）。`config.json` SHA `c2bf235def9d93533087ed8decebe6664bcb26fc98c5a944fd0e5338cb67f968`，index SHA `43e7e17c9c303087297b8bcaf027fa66ca86da94ec91c9ecaa038600a76d8ef4`。R321 `context_embedder` 的同输入复测与 R323 跨 rank 复制投影／shard difference 是不同问题，不共用因果结论。

**Keep 合成 CPU 归因；Reject 以补零或数学恒等代替逐字相同。** [诊断脚本](../artifacts/diagnostics/hyperflow-tp2-cpu-r6/attribute.py)固定种子 `20261201`、`20261202`、`20261203`，使用恰可表示为 FP16 的小整数乘二次幂、CPU Torch 的 Half 输入／输出 `@` 和 `F.linear`（不假定累加精度），以及独立 NumPy FP64 dot。两次运行 [JSON 回执](../artifacts/diagnostics/hyperflow-tp2-cpu-r6/attribution.json) 完全相同，SHA `40e4d85afd9d877311bc2c7976f232fec74e995d29498af1fc7cfbd190359cc5`。没有进程间 collective；本地相加与 concat 只隔离边界，不模拟 HCCL 内部实现。该样例的乘积与求和都是有界二进制有理数，FP64 足以精确表示这些点积；这里不把 FP64 当任意模型输入的逐位标准。

| 对照 | 实测 CPU Half 字差／字数 | 最大绝对差 |
| --- | ---: | ---: |
| AdaLN 输入 `[8,16]`、权重 `[96768,16]`：两半各先转 Half 后求和 vs 全 dot 后转 Half | 7,946／774,144 | `.001953125` |
| AdaLN：两边各按原顺序加同一 bias 后 | 7,625／774,144 | `.001953125` |
| Q down 输出 `[8,743]` 补到 `[8,768]`：有效列，25 个新增列均 `+0` | 0／5,944 | `0` |
| Q dense：只改 down/up rank 743→768，最终 up 输出 | 3／57,344 | `.00390625` |
| Q down `[8,768]`：两半各先转 Half 后求和 vs 全 dot 后转 Half | 2,076／6,144 | `.00390625` |
| Q 将分片 down 相加后交给相同的完整 up：仅改变 up 输入 | 31,665／57,344 | `.0078125` |
| Q 同一 reduced down，up 分两块输出后拼接 vs 完整 up | 0／57,344 | `0` |
| `[1,64,5120]` 的 `context_embedder`：`F.linear(x,w,b)` vs `(x @ w.T) + b` | 22,863／344,064 | `.00390625` |

- AdaLN、Q 的两张局部 dot 和 Half 相加均与相应独立 FP64→Half 对照逐字同；**局部 GEMM 都算对，先舍入再相加仍足以引入差异**。这不是说历史 HCCL 的 110,237／774,144 或 32,438／57,344 差异全来自某个算子。
- Q padding 的 FP64 up dot 精确不变；CPU padded up 对 FP64 圆整 0 差，unpadded up 3 个字差，首处 flat index 37,056 的 `0x4455` → `0x4454`。这是同算式换形状的 CPU 执行差异，未定位到内核实现细节；不是 padding 内容错，也不推翻历史 910A 那个样例的 padding-only 0 差结果。精度策略没有改动。
- 本机两种 `context_embedder` op 各自重复 0／344,064；分别与「FP64 dot 加 bias 再转 Half」及「dot 转 Half 后再加 bias」逐字相同。不同 op 的 22,863 字差不能解释 [R321 同一个实际设备 op 的重复分歧](h3-910a-variant-r321.md#L7-L13)。

### TP2 诊断的通过条件

基线 CPU 复现：即使 split-input 有输出差异且缺 reduce、低秩路径有非有限值及 pad/shard 差异，只要 replica 与重建守卫报告成功，`gating.passed` 仍为 `true`；`+0/-0` 被数值比较当作相同，额外 collective 也没有被拒绝。它们不是新的真机失败；不能仅凭旧退出码或旧报告布尔值给出严格通过。R323 的真实数值仍按原记录判为未通过。

[新版诊断](../artifacts/deploy/variants/hyperflow/hyperflow_tp_npu_canary.py)分别核对三路的形状、同 dtype 重复、有限性、Half 原始字（含 `+0/-0`）、通信调用及当次本地 payload 字节；对分片投影比较同 dtype 的完整对照，低秩额外区分未补零／补零及补零／TP2。独立 stored-value FP64 只描述数值差异，不冒充同 dtype 基准。两个 rank 完成算术后，用一次独立的 INT32 all-gather 汇总两端的**数值门结果**，不读旧 peer JSON；汇总成功时，任一 rank 数值失败使两端的数值判定同为退出码 9。集合通信失败则保留可用的本地回执，不裁定对端。投影计时含各自的完整对照和重复执行，不含主机比对、重建和状态汇总，也不与 R323 的计时直接对比。600 s 进程组超时和新的 INT32 路径待真机验证。用新回执路径，并联合核对两个本地回执和实际 launcher 退出；汇总不证明对方落盘或进程退出。NumPy `--self-check` 是 FP64 合成代数与接线检查，不把 CPU 分片的加法顺序差用作设备门，也没有放宽设备门。

取得授权后，分别固定每个实验的 Half 输入、形状和 checkpoint：在单 rank 的实际 `F.linear`、同岛物理卡 2/3 的 `mm+add` 控制上记录首次与同进程重复，不把换算式或换形状列入同算子复测。TP2 诊断逐 rank 先核输入、权重切片与 padding，再分开比较未 padding 全矩阵、padding 全矩阵、局部 down/combine、固定 down 时的 up；只保存数值摘要。任一实际算子有归因明确的数值变化，仍走 [#11 决策门](https://github.com/lvyufeng/h3-910a/issues/11)，不因最大差相近或 HCCL/reconstruction 过关而放行。两卡诊断不是整模 TP 或部署；其后才核私有 `(t,r)`、六次完整前向和双 VAE。

复现（Linux x86_64 / AVX2，Python 3.12.3、Torch 2.10.0+cpu、NumPy 2.3.5）：

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  timeout --signal=TERM --kill-after=5 75 python3 -B artifacts/diagnostics/hyperflow-tp2-cpu-r6/attribute.py
```

两次诊断进程总墙钟 6.07 / 6.15 s、最大 host RSS 363,800 / 363,932 KiB；不是模型时延、NPU HBM、真实 kernel/copy 或通信计数。初测发现 3 个 padding-only 差后，补了独立 unpadded FP64 对照并重新跑两次。留存的是标量和首个半字，不是张量 payload。

## Singularity #27：只对照同图与原 job

[实验登记](https://github.com/lvyufeng/h3-910a/issues/27#issuecomment-7346684300)固定 `WarmBloodAban/Minimax-h3_Singularity@1259cf16cd0b655ba691a32fb46a409142762972`、原 BF16 SHA `38a30cbf0f29fe143a9a8f3508136b8d437b7b8f71ec93a74fed8bea3333c739`、R323 13 片转换 manifest `040d61082a9574ead88ff9b6612f40961604e6999bfee08d353841facc285663`。不加载资产或运行 RPC；原 `ascend88`、TP8/USP1、encoder TP8、native 50/12/3、单 `input_references` 与有界超时不变。

**基线复现（仅合成输入）。** 旧客户端先核图片哈希再由 multipart helper 重读路径；在两次读取之间替换文件后，记账仍是 23 B 的 `b30ff6cc…`，实际请求体里却是 33 B 的 `20cf7e0e…`。另用 stub 让旧 GET-only 路径收到另一 job/模型的终态，它把新 CLI 的 prompt、seed 和 1344×768／10 s 写到原 job 回执里。两个复现都没有发送网络请求；它们说明旧字段不足以单独证明同输入，不是 R324 两次实跑实际用错图的证据。

**Keep 客户端归属检查。** [单图客户端](../runtime/smoke_singularity_variant.py)只读一次受限的本机图像快照（≤32 MiB）；签名检查、图片 SHA 和 `input_references` 用同一批字节，不落盘第二份图或请求体。先独占写入并同步 attempt 回执，才发一次 POST；收到可核对的应答后，将其绑定到 attempt SHA。GET-only `--wait-id` 恢复使用同一实验根的两份原记录，可以不再提供原图或表单；显式传入任何表单/参考图参数时只做对照，错用即拒。终态身份不符不下载、不写新的成功回执；身份相符的失败仍记录原 job。未确认 POST 和无关联的旧记录只保留作人工对账，不能重投或补造新证据。恢复等待时长与首次提交后等待分开标记；不替代历史 API 与端到端计时。

取得授权后，先对两个独立 job 核对**原始逻辑表单**（含 prompt、seed、尺寸、片长、50/12/3）及**实际入 multipart 的单图 SHA／长度**。整份 multipart SHA 绑定该次 POST 的确切字节，随机 boundary 令两次相同逻辑输入的请求体 SHA 也可能不同。随后在同一私有常驻实例确认参考缓存未命中，再比较图像/文本条件、初始噪声、DiT 输出与双 VAE 边界的摘要；这些需要真实端上证据，不由客户端哈希推断。另做参考一致性、声音和语义盲评；既有亮度 PSNR 或 PCM RMS 差异不是容差。

## 整体验收和恢复

| CPU 回归 | 基线（通过／跳过） | 本轮（通过／跳过） |
| --- | ---: | ---: |
| HyperFlow | 259／1 | 277／1（探针专项 52／52，新增 18 项） |
| Community | 173／1 | 173／1 |
| 通用媒体与部署回执 | 179／0 | 193／0（新增 14 项 Singularity 客户端） |

最终合并回归的三个套件用时分别为 37.940／12.519／1.175 s，仅是本机测试时间。HyperFlow 新探针 SHA-256 `00430ed938687255acb3953eaae43e1b664568f7dbda1a86c5edaa899c9c5e88`，Singularity 新客户端 SHA-256 `41ba8713fb298f9537b66a0344a23e51243d8d31507d9412232a9413346effd6`。

Singularity 的中间回归曾因旧测试硬匹配 `data=body` 等源码字面量失败；改为 AST 检查单一 POST 边界，并用 stub 验证实际执行和失败场景后全过。四种图像扩展名、改写后的快照、超限或错误文件头、POST 未确认、旧/混杂回执及外来终态均有覆盖。没有更改采样或运行时精度约束。

未改动的其他路线回归：Pika 441 通过／13 原有跳过，FastH3 V2 默认 310／3（包括长形状 opt-in，本轮未重跑该长形状），LightX2V 文本探针 20／0。LightX2V 全套 116 通过、3 跳过、1 条**既有严格失败**：NumPy 和 Torch 合并对照仍有 1／48 个 FP32 字不同（最大 `1.4901161193847656e-8`）；与 [基线记录](h3-910a-variant-cpu-continuation.md#lightx2v-22)一致，未改断言、后端、容差或动态 LoRA 路径。首次跨路线调用因此按错误退出，随后分开验证另外三套，未把它计成全通过。

Project #10 仍缺 `read:project`，活字段未读写。#21/#23/#27 均 open、`lvyufeng` 执行，native blocked-by 空。owned live scan 仅 4090 空闲、`ts-217` 有 15 个计算进程；历史真 910A `ts-58/88` 的只读探针仍是 SSH 认证失败，两者归类 dormant，无额外 opt-in。没有本任务租约、不用其他项目 lease、不以编号 910B 替代。下一次先恢复 Project 和主机访问、取得明确授权和 live claim，再跑已登记的诊断与各自的真实请求；当前保留 #11 数值门、`master`、原 H3 49 NFE 和 FastH3 Omni 不动。
