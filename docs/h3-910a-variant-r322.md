# 真 910A 独立候选 · 实机记录 R322

[主任务 #21](https://github.com/lvyufeng/h3-910a/issues/21) · [八项部署清单](h3-910a-variant-deployments.md) · [R321](h3-910a-variant-r321.md)。本轮只使用明确授予的 ts-58/88 真 910A 和只做 staging/CPU 的 ts-134。原生 H3、FastH3 Omni、#1/#11 不变。以下把单元检查、模型去噪、音画结构、质量和性能验收分开。

## Turbo：两档各 8/8 rank，实际执行了 4/8 NFE

| 独立模型／实机 | 动态适配器 | 第一对 864×480／名义 5 秒（显式124帧）实测 | 终态 |
| --- | --- | --- | --- |
| v1.0 4步 / ts-58 | 312 个真实逻辑模块，128/128，6/3 | loader 209.192–222.230 s，20.5414 GiB/rank；条件 125.80 s；完整去噪 555.37 s；每步 8 个同步计时记录的最大值 `436.483, 99.149, 5.322, 5.371` s | failed 1,519.350 s，video VAE NanToNum；无 MP4 |
| v1.2 8步 / ts-88 | 363 个真实逻辑模块，312×128 + 51×16，12/3 | loader 215.309–222.997 s，20.5414 GiB/rank；条件 128.26 s；完整去噪 568.07 s；`423.594, 104.087, 5.169, 5.310, 5.300, 5.308, 5.274, 5.258` s | failed 1,554.143 s，同一 video VAE 路径；无 MP4 |

全部 TP8/USP1、encoder TP8、真 910A/HCCS 两个岛，绑定校验 fail-closed，没有静态合并、原生 fallback 或运行期 CPU 权重 offload。单条诊断形状 `[1,7,15488,128]` 使用 32 cores, Br=128 Bc=352 和 key limit 15448；ts-88 私有缓存用上轮同机同形状完整 object+metadata SHA 预填，仍存在大量其他 cold CANN/torch_npu 工作。ts-58 本轮最初无这项 seed。不能直接拿跨主机差值评 4 vs 8 性能，**~5.2–5.4 s 是后段 DiT 单步，不是 5 秒片墙钟**。各步日志有些前缀会被 `tqdm` 破坏，提取工具保留七个可标 rank 和一个不可标 rank 的八条记录，不把匿名值冒充带 ID 的逐 rank 计时。

第一对作业只发送各一次：[两条 job ID 与去噪记录](https://github.com/lvyufeng/h3-910a/issues/22#issuecomment-7292822825)。两端错误栈汇聚到远端模型代码 `video_vae/flash.py:64` `_sdpa_attention`，原 NPU `NanToNum` 无支持 engine。无爬过终态的 POST replay；关闭原私有服务和编译 helpers，再做小范围同语义修复。

### 修复边界

[私有 VAE overlay](../artifacts/deploy/variants/lightx2v/runtime_overlay/prepare_vae_nan_private.py) 仅作用 new runtime 的 streaming video decode。复用 [R126 精确兼容](../artifacts/diagnostics/round126/native_sources/nan_compat.py) 的 IEEE bits/classification 和 native dtype `where`，不是将所有非有限值都清零。两台真实卡，各 **24 次、786,564 values、0 个原始字差**：每个 Half bit pattern、自定义 replacement、FP32 代表性字、signed zero、函数／方法／out／inplace。退出后 scope 原样，HF32 禁用。第一次独立 canary 为了私有环境覆盖了 CANN 注入 Python 路径，缺 `te_fusion`，在 set_device 失败；恢复 `set_env` 的路径之后通过。

新实验使用另一组 loopback 与 file roots，只有相同主机、相同兼容源码的通过回执才能启动。同原任务但全新作业 ID/终态证据，未重投不可知旧作业。成片/验收另记。

## Ref2VA、社区模型和独立并行路径

- **Ref2VA 已到两台 910A。** 官方 `MiniMaxAI/MiniMax-H3@42ed227e…`：两台各 81/81、144,051,182,613 B、peer manifest SHA `aba44b5d9cb52e0f6ee56fd9789eddd86dd2a3ae599612fb6e938dacd8b0a393`。各 56 个对象在本地重新比 SHA 后硬链接（只读复用），25 个对象合计 66,300,882,339 B 从指定下载机直传，包括真实不同的 13 个 Ref2VA DiT 分片；不存在客户端中继。两个 verified receipt 和原来源仍在；监听端和短时凭证已停/删除。
- **Singularity V2。** CPU-only 指定服务器用真实 66,280,498,488 B 制品完成 13 个 native grouped-QKV FP16/F32 shards，共 **66,280,485,392 B**，prepare receipt SHA `be68cdf109f22665d8c9b618bc8967c9e5f718b11282c0b9dc33fa7240d6325d`。[完整 byte audit](../artifacts/deploy/variants/community/verify_singularity_native.py) 独立按 `[3,56,128,input] → [56,3,128,input]` 验 QKV、直接比 FP32；第一次 audit readiness cap 40 分钟提前到期，没有重新跑造权重；后续审计在已发布的输出目录读回。FP16 路径仍需同代 NPU 与质量评估。
- **Pika 原版。** [native re-noise bridge](../artifacts/deploy/variants/pika/pika_native_denoise.py) 固定六次实际 forward/十次正确次序的噪声抽取（每请求 seed+1），FP32 latent，保留参考不更新；Ref2VA 仍明确拒绝走 FL2VA。真实 FL2VA 制品 `8ed6115d…` 读到 624 F32，312 LoRA logical，128/128，156 个独立 Q/K/V pairs，52 个 gate/up B 调换。[PEFT 动态绑定候选](../artifacts/deploy/variants/pika/pika_peft_dynamic.py)经过完整真 payload 的 host CPU 转换和 stub slots：FP16 round-trip 691,714,692/691,798,016 个 F32 words 改变，6,985 个非零变为零，max abs `0.00011703372001647949`，没有溢出。不是实际 NPU manager 或质量结论，转换必须作为明确精度候选。带 Torch 的 Pika 全套 306 tests（301 通过，5 跳过）；修正了假定运行机没有 Torch 的三条测试，并改用保留 JSON 文件字节的复制方式。
- **HyperFlow。** [Tensor parallel 规划／原型](../artifacts/deploy/variants/hyperflow/hyperflow_tp.py) 给 708 键精确 shard，56 heads 正常切分，按 release 保留 SwiGLU 次序和 rank64 padding，16 FP32 island 复制。FakeTP 参考验证和 ndarray roundtrip；单卡/TP2/4/8 预估权重 26,162/13,915/7,732/4,640 MiB 每 rank，**不是已测显存**。找出旧统计 TP8 因 factored `to_out` 跳过其他低秩，少计 303,407,104 B/rank。在 ts-134 的 CPU Torch 环境通过全部 29 个 TP 用例。更早的超时、余下全套或 NPU 测试并未通过此条放行。R321 第一个投影重复不一致的问题仍在，不给模型精度/速度结论。
- **FastH3 V2。** [分头 oracle](../artifacts/deploy/variants/fastvideo/vsa_h3_replay.py) 修复参考把 head0 block map 误作所有 heads；gate 此前就分头。新增 [Torch 稀疏诊断实现](../artifacts/deploy/variants/fastvideo/vsa_910a_torch_candidate.py) 对前缀和 video 查询分 bucket，只用选中有效 K/V 走 softmax，仍加训练 gate 的全块压缩项，记录语义 work 和实算 padded cells。第一次真 CPU Torch 暴露 query-valid 2D 的 nonzero 错按 3D unpack，修复和增加回归；repo 层级与原文件 pins 齐全后 **180/180 CPU Torch 测试通过**。小形状并不保证 padded work 低于 dense。仍没有 full-length 910A V2 kernel/服务，不将 NPU 官方 dense fallback 当 V2。
- **Larry。** [native bridge](../artifacts/deploy/variants/community/larry_native_denoise.py) 用实际正 logits→显式 cast→负号/乘 slope→保留原除法与双钟，门控真 259 个在场 hooks，明确不借同 seed CPU 噪声。固定作者源码 oracle 的 15 测试过，六步合成 Half trajectory 逐字一致；去掉 slope 乘/除会使 1/64 Half words 变（max 0.0001220703125）。NPU RNG 及完整生成仍未验。
