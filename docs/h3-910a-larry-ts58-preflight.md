# Larry v4：ts-58 恢复后的真机源码与双 VAE 预检

[部署主任务 #21](https://github.com/lvyufeng/h3-910a/issues/21) · [只读预检登记](https://github.com/lvyufeng/h3-910a/issues/28#issuecomment-7382714203) · 2026-12-03 只读预检／12-04 单算子诊断（北京时间）

12 月 3 日的只读预检以 `ea7643c03bc0a1a5fbfc46661953c80d35d4ee6f` 为基线。用户单独同意使用 dormant `ts-58` 查看预置源树；当时未启动 worker、执行 NPU 算术或解码样片。只回传标量和摘要，没有传回私有源码、权重、激活或媒体。`devbox` 未编译或下载环境、镜像；原机使用既有 Python 3.12.16，只核 CANN 9.2.0 环境脚本存在。后续获准的 AB02 启动记录见下文。累计仍为 **4/8 有历史真 910A 有声样片、0/8 完整生产验收**。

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

**Project 已恢复；首轮预检因时钟偏差停在启动前。** 2026-12-04，[已授权单算子登记](https://github.com/lvyufeng/h3-910a/issues/28#issuecomment-7399282895) 后现场回读 Project #10 可写、#21/#28 均 `In Progress`、执行人 `lvyufeng`、无开放的 native blocked-by。首次精确租约在管理机 UTC 02:45:10–03:45:10 有效，但目标机时钟慢约 **1 小时 55 分钟**，预检误判租约尚未开始；[对账](https://github.com/lvyufeng/h3-910a/issues/28#issuecomment-7399433035)确认未建目录、未启动探针、无本实验残留，租约已释放。未修改主机时钟、Project 字段或 #11。

### AB02 单算子启动失败

**保留租约交接修复；不把这次启动计为 Conv1d 实测。** [登记](https://github.com/lvyufeng/h3-910a/issues/28#issuecomment-7399939035) · [现场结果](https://github.com/lvyufeng/h3-910a/issues/28#issuecomment-7400101530) · [实际执行提交 `d84e3dc`](https://github.com/lvyufeng/h3-910a/commit/d84e3dc14d00f6b2036f9837d970ceed0f14d2f6)。2026-12-04，目标确认 8 张 910A、物理岛 0–3／4–7，诊断仅暴露卡 0。管理机租约 UTC 03:21:06–04:01:06，实际加载前的目标 BOOTTIME 样本已过 8.732374 s，租约保守余量 2,255.279435 s，未改主机时钟。

| 阶段 | 原机回执 |
| --- | --- |
| 音频资产 | 在原机重验 605,429,308 B checkpoint 的完整 SHA、header、配置及源码，墙钟 0.470805 s；仅物化两个 F32 投影，共 270,336 B，未出机。 |
| 启动 | 子进程退出 1（非超时）；launcher 墙钟 20.788466 s，其中诊断 15.245285 s。CANN/GE 初始化报缺 `decorator`；原机只读核到模块已在预置 `compiler`，旧入口只接了 `site`。旧回执的 `phase=conv1d_trials` 只表示进入了执行函数，`trials=[]`；无 AMP、投影音频 dtype/数值、算子时间、显存峰值、kernel/copy/collective 或 rank-max 实测。未运行探针的 HF32/JIT 写入。 |
| 对账与释放 | 保留私有回执。attempt SHA `eb5517d78f83a84c91107c2d2665af2873a9a438ce697875d743149371f5d0da`，receipt SHA `19d9ef8b08d991e8ef05915cacb8f96ff8ad73d04dc7e14753c510bb98f16f87`。0 个实验进程、socket、FIFO、活动 Unix 路径或 NPU 计算进程，八卡空闲；`ts-58` 租约已释放并回读。 |

### 修复已通过本地回归，真机待新授权

[纯标准库契约](../artifacts/deploy/variants/community/larry_audio_probe_contract.py)、[独立探针](../artifacts/deploy/variants/community/larry_audio_projection_probe.py) 与 [专用启动脚本](../runtime/run_larry_audio_projection_probe.sh) 不接入服务。原 Larry sampler、worker hook、服务启动脚本与精度门保持不变。

- **范围：** 仅取原机音频 VAE 权重里的 `dec_in_proj.weight` F32 `[2048,32,1]` 与 `dec_in_proj.bias` F32 `[2048]`，用固定合成 Half `[2,32,207]`（SHA `1fdadf032c9c6d09e814bd667fedab86a369c57f2936d8db0f1d4d0e8a9dbcdf`，不是真实 Larry 末态）跑单进程、物理卡 0 的 Conv1d。不加载 EMA、FL2VA 其它权重，不建 DiT/TP，不运行完整 VAE 或成片，权重与激活不出机。
- **六次有序试验：** 原路径、反归一化前扩宽、反归一化前扩宽重复、反归一化后扩宽、反归一化后扩宽重复、原路径再次。每条都记录入参/参数 dtype、实际 NPU AMP 状态、单进程墙钟和本进程 allocator 峰值；试验后核对 Half 样本逐字未变，并把 HF32 与 JIT 进程开关恢复到入场值。
- **判定：** 只把可识别的单行 Half 输入／FP32 参数报错且后续同步成功，计为同步类型拒绝。对缺行、后续 ACL 错误、OOM、kernel 不支持、反向 dtype 报错停止并保留回执。跨 dtype 不强转比较；重复拒绝必须是同错误类型、同输入字。用现有 torch 2.10.0+cpu 校准：有 bias 报 `Input type (c10::Half) and bias type (float) should be the same`，无 bias 报 `expected scalar type Half but found Float`。`ce9cb19` 修正了旧版漏收小写 `float`、把无 bias 的方向写反两处问题；NPU 报错文字尚未现场观测。
- **前置条件：** `execution-gate.json` 绑定有效 #28 登记、实时 `In Progress`、脚本 SHA、原始 `ts-58`/dormant 租约 UTC、管理机校验 UTC 和目标机的 boot ID／`CLOCK_BOOTTIME` 样本。管理机读共享租约记录的时间必须在目标采样之后；探针从「到期 UTC 减管理机校验 UTC」再扣掉目标样本的**全部**已过时间，不依赖目标机墙钟，不延长租约。目标重启、样本是未来／超过 90 秒、保守余量不足 300 秒或原 TTL 超过一小时，均拒绝。交接不是授予租约，执行者仍须实时读回实际持有记录。之后才在原机校验音频 checkpoint 全量 SHA、header、源码、配置和回执。`--describe` 不读私有制品、不触卡。
- **本地 CPU 算术：** 同一合成样本的原路径两次均被 FP32 bias 类型门拒绝，输入零字差；前扩宽和后扩宽各自重复的输入、输出均零字差。前／后扩宽之间，输入不同 **4,992/13,248** 字，Conv1d 输出不同 **845,632/847,872** 字。不是 910A 数据，不构成精度批准。JIT 进程内写入和还原都要求读回；真实预置 torch_npu 的接口响应仍待现场核实。AMP 只接受 `torch.is_autocast_enabled("npu")` 明确返回 `False`；查询报错、返回 `True` 或未知状态均停，不用无参或 CPU 状态替代。
- **启动验证：** 入口接上同一预置运行树的 `site:compiler`，不安装包、不引入服务 overlay。探针在读 checkpoint 或导入 `torch_npu` 前，只解析 `decorator` 的导入位置并核它确实在 `compiler` 下；模块缺失、被其它 `site` 遮盖或链接到外部都停止。回执区分依赖、制品、后端导入、设备初始化、进程精度守卫、操作数传输和 Conv1d 试验。[启动器回归](../artifacts/deploy/variants/community/test_larry_audio_probe_launcher.py) 5/5、[依赖回归](../artifacts/deploy/variants/community/test_larry_audio_projection_probe.py) 3/3；既有 CPU 环境 Community 全套 **239 项，238 通过、1 项既有 skip**。依赖回归首跑有两项因测试隐藏系统路径后全局刷新导入缓存、误触标准库 `csv` 而失败；改为只刷新合成目录的缓存后通过。修复后的 CANN 初始化仍须获准上机验证。

### 获准后的执行顺序

1. **先核 Project 和授权。** 查 Project #10 的实时字段和 #28 项，确认执行人及 native blocked-by，登记本次范围并回读 `In Progress`。缺 `read:project` 时不要由本地旧回执填写状态。单独取得这次单算子 A/B 的 `ts-58` 授权，再实时只领取 `ts-58`，确认是 `ascend58`／8×910A、卡 0 空闲、无当期 CI 命中。其他 dormant/CI 机器不算替代。
2. **新建独立目录。** 原机使用 `/home/h3-larry-audio-probe-` 加 8–32 位小写字母数字的新名称，根目录及 `home,tmp,cache,cann,log,extensions` 都为当前用户所有、权限 `0700`。只复制评审分支上的启动脚本、探针和契约三个源码文件；分别在两端对比 SHA-256。不复制权重、环境、激活或媒体。
3. **先取目标时钟样本，再回读共享租约。** 目标端在验完拓扑和目录后取 boot ID 与 `time.clock_gettime_ns(time.CLOCK_BOOTTIME)`；管理机收到后立即从共享租约存储回读本次精确记录，再取 UTC 校验时刻。将两端样本并入 [探针规定的交接字段](../artifacts/deploy/variants/community/larry_audio_projection_probe.py#L167-L237)，在原机以 `0600` 新建 `execution-gate.json`。不得改写原租约 UTC 或手工挪动样本。只调用一次 `bash ./run_larry_audio_projection_probe.sh`。它复用 CANN、`site` 和 `compiler`，清掉继承的 Python／动态库路径；探针限 180 秒，另有 10 秒终止宽限。
4. **对账后释放。** 退出、超时、SSH 回包丢失都先在原机对账 `attempt.json`、`receipt.json` 以及仅属该实验的进程、设备占用和 IPC。无终态不重投，也不用另建目录来掩盖未确认结果。只保留可公开的标量和摘要，私有报错、权重和激活不出机；核对无残留后释放该次租约，把结论回填 #28/#21 与 Project #10。

回执只证明该次诊断的入参 dtype、实际 AMP、同步行为、逐字比较与状态恢复；不构成六步前向、双 VAE、音画或精度通过。视频另记，不用一个全局 autocast 盖住两路差异；未经独立精度决策不把任何 cast 放进服务。

后续用新授权租约、从既有源树准备独立私有快照，再按**原历史规格** 864×480／124 帧、seed 324/325、六步 12/3 验实测 8 rank TP8/USP1、encoder TP8、259 投影实际命中／52 scopes、六次完整前向、双 VAE 与最终有声 MP4。不重投旧 ID，不绕过私有启动门。标准几何仍按 [八项矩阵](h3-910a-variant-deployments.md) 单独验收，不替换产物或放宽原精度门。
