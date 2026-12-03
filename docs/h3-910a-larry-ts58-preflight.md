# Larry v4：ts-58 恢复后的真机源码与双 VAE 预检

[部署主任务 #21](https://github.com/lvyufeng/h3-910a/issues/21) · [#28 实验登记](https://github.com/lvyufeng/h3-910a/issues/28#issuecomment-7382714203) · 2026-12-03（北京时间）

基线 `ea7643c03bc0a1a5fbfc46661953c80d35d4ee6f`。用户单独同意本轮使用 dormant `ts-58`；只做预置源树的**原机只读预检**。没有启动 worker、提交模型作业、执行 NPU 算术或解码样片；只回传标量和摘要，没有传回私有源码、权重、激活或媒体。本地 `devbox` 没有编译、下载环境或镜像；原机使用既有 Python 3.12.16，确认 CANN 9.2.0 的环境脚本存在，未启动其运行时。仍是 **4/8 历史真 910A 有声结构冒烟、0/8 生产验收**。

## 主机、旧作业与现有制品

- **设备：** `npu-smi info` 独立读到 8 张 910A、0 个计算进程。`npu-smi info -t topo` 回报物理岛 `{0,1,2,3}` 和 `{4,5,6,7}`；28 个无向设备对中 12 HCCS、4 PHB（0↔4、1↔5、2↔6、3↔7）、12 SYS。输出 SHA-256 `e13313447143e54d66f9696fde435b3a4a6bece39e7ee842c3a1473b1651cd6b`。这次证明物理拓扑，不等于新服务的 TP 分片或 collective 已实测。
- **租约：** 使用已安装舰队 CLI，临时 roster 只保留 `ts-58` 原 dormant 条目，实时核 `FREE` 后记入桥接服务共用的租约存储，没有改主 roster 或选其他机器。23:17:37 取得 60 分钟租约；预检后确认 0 个计算进程、旧实验无 cwd 残留、新运行根不存在，再释放，23:32:47 前读回租约表为空。未动 `ts-88`、CI 池或现网。
- **旧失败已对账：** `video_gen_5d023d573ff84d20aa250c286df681c5` 终态回执 SHA `1d7c472148a0cffb21429bdcb53f700e8b56d0277865fe651714c436ee3d3ff1`，API 159.33374858 s，旧 `IndexPutV2` 失败仍无成功 NFE 回执、无 MP4；原清理回执 SHA `2e246886eb7a0bac39b8e84015662923a1ce96281b3e72b0663d848bcebb85f7`，旧 run 的 cwd 进程数 0，loopback 28490/28491 都拒绝连接。未重投。新 recovery runtime/control/run 均未建，不把源树存在当成新实例已备妥。
- **制品：** 冻结 Larry 发布 `43a74557ac3f6539db8e0f2a959d03feb7a81480`。EMA 文件存在、779,849,816 B；历史完整 SHA `5f3a626cd72c93a8b9318d6760c510bc5092d2ab13aaba1f932c5bab07a416d3` 本轮未重新全读。FL2VA 原本机回执 SHA `8a8b517d68c06d7b4fa480f29bde24f849382f5dc575441eacf7fbd8f7c59392`，记载 81 对象、144,051,182,625 B、清单 SHA `27505a455257e52ba4d56757ab849e8480a4f21b1cfeaa1ffae4035ed6859eb9`；未重新全扫或加载。历史同机 `NanToNum` 精确兼容回执 SHA `a59ca630116e47ce5dabe254e5472921d2845ab66135c2f71b66940eaf590f6d`；24 次通过并恢复、源码 SHA 与准备器的 `425b31ed105dc490a2d9817a3769fa6a1c9f337bb21c63656cfc6c39eb0c4252` 相符，不是本轮重跑。

## 双 VAE：接线已核；实际算子行为未测

**Keep 源码／权重头部诊断。** 在 `ts-58` 的预置源树上，最终 pipeline **确实是** `f4be02f3aa3ee273a02bff491931fdf84a1acf4ee50051bd9d3106434514d473`，不是 [R5 中间归档](h3-910a-larry-pika-cpu-handoffs.md#L13) `99262a6f…`。原机用已有 Python 解析源文件，只返回 SHA、调用位置与 dtype 元数据。branch `9009d843a5097f2193d3b1aeb36a679e7ec51d88e655d791738a576a910cd0ea`、原 worker `ba93ac7c418325e67f4a8a73732dc7f3727a738066759f131bc64d66195f9302`、form helper `d5bc5cb997b83a7295231b72977ce1e0db45e1874df154b7f4b3264091958829` 与准备器的相应引脚都对上。

| 现场边界 | 只读确认的事实 |
| --- | --- |
| 两路 unpack | 最终 pipeline 第 1928 行的拆包方法无显式 dtype 转换；实机 `packed_tokens` SHA `20994e723054071e34acc41398e9d1636c226802e49894ac9162f5a808feb06f`，其正常路径只有 reshape/permute/contiguous，视频用一元 `einsum` 作轴置换。第一次分类误把视频调用列作未知；第二次按同一 SHA 复查正常路径，排除误读。CPU 合成回归已见两路 Larry 末态为 Half；本轮未运行真实请求读取张量 dtype。 |
| 音频 | 最终 pipeline 第 2090 行直接把 `audio_latent` 交给 `self.audio_vae.decode_latent`，该调用在本方法内不处于显式 autocast；检查到的 model runner `execute_model` 也无词法 autocast，不等于证明运行时全局状态。VAE 源码 SHA `b890a0e9a5558dbdaa8d3cc37ae2a6d4e4dc22305509b017c57043c20625eaf9`：构造显式 FP32；第 1186/1191 行以 `latent.dtype` 建均值与标准差，第 1196 行直接送 `latent * std + mean`。原机 32 kHz、32 latent channels 的音频模型入口未加 cast，DAC `decode` 首个算子是 `dec_in_proj`（Conv1d，源 SHA `ec04939602d4710d039e83f558a7572547669652f7fa967e3de0a3b6c48cfd48`）。只读 **122,960 B** safetensors header（SHA `c1a7c0a5c9f1905ba1f1659df4180f94ccf8ba614a07f526edb31bef2b37f3e2`），实物列 `weight F32 [2048,32,1]`、`bias F32 [2048]`，未读 tensor payload。 |
| 视频 | 最终 pipeline 第 2100 行显式请求 FP16 autocast，2110 行原样传 `video_latent` 给流式 mux；其源码 SHA `58901fbb6177b6d5aa232d6ccdb0644b832fed93e45c3c8ac51cc3700a82bfc1`，经 `decode_with_chunks`。原视频 VAE 构造先 FP32，另有解码 Linear 的 FP16 materialization；不称全模型 FP16。NPU platform SHA `8f55e9c514bbc2a2b2fd3c4c347a3dcb2a953685312534adb34ce799e7c70a78`，有 `torch.npu.amp.autocast(dtype=dtype)` 和异常回退到空 context 的源码分支；未执行，不能假定实际 autocast 或视频数值。 |

因此，**音频的 Half→FP32 参数边界风险已在确切现场源码和真实文件头得到支持；没有新的 NPU 报错或成功 NFE**。发布者是先转 FP32 再进双 VAE，而“Half 去归一化后再转”与“先转再去归一化”在 R5 合成例已经不同。不能临时插入 cast、把转换当作性能优化或声称与上游精度等价。三段远端只读脚本墙钟 1.082／0.066／0.041 s（不含 SSH）；没有新的生成冷/热时间、rank-max、HBM、kernel、copy 或 collective 数据。

## 下一次实机实验

**Awaiting approval / tracked follow-up。** [实验登记](https://github.com/lvyufeng/h3-910a/issues/28#issuecomment-7383857897) 已固定假设和边界；Project #10 的现用凭证仍缺 `read:project`，未更改活字段。#21、#28 都 open、执行人 `lvyufeng`、原生阻塞列表为空，[#11](https://github.com/lvyufeng/h3-910a/issues/11) 未改。

### 可复核的诊断已经就绪，但尚未在卡上运行

[纯标准库契约](../artifacts/deploy/variants/community/larry_audio_probe_contract.py)、[独立探针](../artifacts/deploy/variants/community/larry_audio_projection_probe.py) 与 [探针回归](../artifacts/deploy/variants/community/test_larry_audio_projection_probe.py) 只新增于社区档目录，没有改动 Larry 的 sampler、worker hook、私有启动脚本或服务配置。

- **范围：** 仅取原机音频 VAE 权重里的 `dec_in_proj.weight` F32 `[2048,32,1]` 与 `dec_in_proj.bias` F32 `[2048]`，用固定合成 Half `[2,32,207]`（SHA `1fdadf032c9c6d09e814bd667fedab86a369c57f2936d8db0f1d4d0e8a9dbcdf`，不是真实 Larry 末态）跑单进程、物理卡 0 的 Conv1d。不加载 EMA、FL2VA 其它权重，不建 DiT/TP，不运行完整 VAE 或成片，权重与激活不出机。
- **六次有序试验：** 原路径、反归一化前扩宽、反归一化前扩宽重复、反归一化后扩宽、反归一化后扩宽重复、原路径再次。每条都记录入参/参数 dtype、实际 NPU AMP 状态、单进程墙钟和本进程 allocator 峰值；试验后核对 Half 样本逐字未变，并把 HF32 与 JIT 进程开关恢复到入场值。
- **判定只收窄，不放宽：** 只有完整的单行 Half 输入／F32 参数同步类型拒绝才算原假设成立；缺行、带后续 ACL 报错、OOM、kernel 不支持、反向 dtype 报错一律按未判定处理并停。跨 dtype 不做任何 cast 来拼比较，原路径成功与两条扩宽路径只按各自 dtype 逐字比较；重复性要求同状态、同错误种类且输入零字差。方向与拼写已用本仓库既有 CPU 环境（torch 2.10.0+cpu）实测校准：Half 输入配 F32 权重与 F32 bias 报 `Input type (c10::Half) and bias type (float) should be the same`，无 bias 时报 `expected scalar type Half but found Float`（`expected` 是输入 dtype）；反向的 F32 输入配 Half 参数（`expected scalar type Float but found Half` 等）不是证据。上一版正则把方向写反且只认大写 `Float`，真机原路径的拒绝会识别不到而直接中止，已在 `ce9cb19` 修正。
- **前置条件：** 探针 `--diagnostic-only` 会先核执行交接（已核的 #28 起始评论、Project In Progress、脚本 SHA）与**新鲜** `ts-58`/dormant 租约，再原机重验 checkpoint 全量 SHA、header、源码/config/回执 pins。任何不满足即不执行；`--describe` 是纯 CPU 路径，永不触卡。
- **本地已验：** 用已有的本地 CPU 环境（无安装）跑通契约 21、探针 21、community 目录全量发现 224 项（1 项为历史上缺私有 source fixture 的既有 skip）。回归曾暴露三处真问题并已修正：租约字段类型异常此前抛 `TypeError` 而非拒绝；类型门只看首行会误收后续 ACL 报错的异步失败；类型门方向写反且只认大写 `Float`，真机原路径拒绝会漏判。另有 `execute()` 曾绕过 JIT 守卫直接调 `torch.npu.set_compile_mode`，API 缺失时会抛 `AttributeError` 而非明确失败，已改为走守卫。新增的六条试验路径用例用**真实 torch conv1d**（合成 FP32 参数、固定 Half 样本）在 CPU 上跑通：原路径两次均以 `input_bias_type_mismatch` 被拒且输入零字差，扩宽前／后各自重复零字差，扩宽前 vs 扩宽后在输入 4992/13248 字、输出 845632/847872 字上均不同（与 R5 合成 VAE 交接记录的"先后扩宽不等价"一致）。这是 CPU 算术，不是本机 checkpoint、不是 910A 结果、也不构成精度批准；`executed: false`。

Project 恢复读写并另获批准后，按下列固定步骤执行；未获批准前不创建 run 根、不领租约、不触卡。

```bash
# 仅在已取得新鲜 ts-58 租约、Project 已登记 In Progress 之后：
root=/home/h3-larry-audio-probe-<new-id>          # 新目录，chmod 700
install -m 700 -d "$root" "$root"/{home,tmp,cache,cann,log,extensions}
# 把探针与契约两个文件放入 $root 并在 devbox 记录它们的 SHA
cat > "$root/execution-gate.json" <<EOF
{"scope":"larry_first_audio_projection_only",
 "start_comment":"https://github.com/lvyufeng/h3-910a/issues/28#issuecomment-7383857897",
 "project_in_progress_verified":true,
 "lease":{"host":"ts-58","pool":"dormant","claimed_at":"<UTC>","expires_at":"<UTC>"},
 "runner_sha256":"<sha256 larry_audio_projection_probe.py>",
 "contract_sha256":"<sha256 larry_audio_probe_contract.py>"}
EOF
chmod 600 "$root/execution-gate.json"
cd "$root"
export HOME="$root/home" TMPDIR="$root/tmp" XDG_CACHE_HOME="$root/cache" \
       ASCEND_CACHE_PATH="$root/cann" ASCEND_WORK_PATH="$root/cann" \
       ASCEND_PROCESS_LOG_PATH="$root/log" TORCH_EXTENSIONS_DIR="$root/extensions" \
       ASCEND_RT_VISIBLE_DEVICES=0 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
       TORCH_DEVICE_BACKEND_AUTOLOAD=0 TORCH_COMPILE_DISABLE=1
unset RANK LOCAL_RANK WORLD_SIZE LD_PRELOAD ASCEND_VISIBLE_DEVICES
source /usr/local/Ascend/cann-9.2.0/set_env.sh
exec /home/h3-variants-21-cpython-20261130/venv/bin/python -s -B \
     "$root/larry_audio_projection_probe.py" --diagnostic-only
```

回执只证明该次诊断的入参 dtype、实际 AMP、同步行为、逐字比较与状态恢复；不构成六步前向、双 VAE、音画或精度通过。视频另记，不用一个全局 autocast 盖住两路差异；未经独立精度决策不把任何 cast 放进服务。

后续用新授权租约、从既有源树准备独立私有快照，再按**原历史规格** 864×480／124 帧、seed 324/325、六步 12/3 验实测 8 rank TP8/USP1、encoder TP8、259 投影实际命中／52 scopes、六次完整前向、双 VAE 与最终有声 MP4。不重投旧 ID，不绕过私有启动门。标准几何仍按 [八项矩阵](h3-910a-variant-deployments.md) 单独验收，不替换产物或放宽原精度门。
