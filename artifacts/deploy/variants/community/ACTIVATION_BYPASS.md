# Larry v4-600 EMA：推荐 activation-bypass，非 merge

[第一阶段准备器](<README.md>) 的离线 merge 保留为显式数值候选；本新增路径是作者推荐的两个 activation GEMM：

```text
out = original_native_forward(x) + Linear(Linear(x, A), B)
```

[larry_bypass.py](<larry_bypass.py>) 不生成 `B@A`、不改 base weight、quant method 或原有 collective，不调用现有 FlashGen native LoRA loader，也**不改 sampler**。完整安装前校验固定 Larry 全文件 SHA/header、全部259目标/rank、物理 TP shard、class/tuple/bias/gather/reduce ABI、dtype/device；无匹配即报错，不给“无 hook 仍成功”fallback。所有因素仅在安装时搬到当前设备，forward 不做 CPU 权重 offload。

## Exact oracle 与当前证据

[portable tests](<test_larry_bypass.py>) 从固定 [Larry node source](<sources/larry_nodes.py#L281-L305>) **抽取真实 `_FrugalLoRA.bypass_forward` 方法**作为独立 oracle，用相同 FP16 operand/output + FP32 GEMM accumulation 的 NumPy backend 执行：单 projection 的输出 bits 完全相同。

**11 tests passed / 0 skipped**，Python3.12.14 + NumPy2.3.5；见[验证回执](<activation_bypass_verification.json>)。覆盖 QKV/fc1 TP2行选择、row gather-before-A、F32 base output和tuple/bias ABI、AdaLN完整输出增量、cache restore/变更拒绝、权重未改变与原 forward 恢复。这里是**实现/舍入边界测试，不是实际 NPU 前向**。首轮 NumPy测试缺 `.contiguous` backend适配导致一个错误，已在回执记录，修复后全部通过。

## 真正 TP 映射

- **QKVParallelLinear**：输入已复制完整hidden，B连续 `[Q_all,K_all,V_all]`。TP rank分别取每个区的本地head行，得到 `[Q_rank,K_rank,V_rank]`，**不要 grouped-QKV 再重排**；后者只属于 native checkpoint 源文件加载。
- **MergedColumnParallelLinear fc1**：B取 `[gate_rank,up_rank]`，没有 Diffusers swap。
- **RowParallelLinear out/fc2**：原 base forward 继续运行其local-W GEMM与原 allreduce。LoRA额外从**明确已验证的同一个TP coordinator**按列all_gather输入，再做完整A GEMM、完整B GEMM、加到已reduce base输出；不allreduce已复制delta，避免乘TP倍数。
- **AdaLN ColumnParallelLinear gather_output=True**：原base forward先完成gather和bias，之后加完整B(A(x))。安装期间清空并暂设模型/51个AdaLN的cache引用为None，避免旧cache绕过新projection。恢复前校验全部hook和cache身份，随后恢复并再次清cache。

为什么首版不用 `allreduce(A_local*x_local)`：该归约在数学上相同，却改变half中间舍入。固定微型counterexample有 **6/21 half words不同，max_abs=1.52587890625e-5**，见[回执](<activation_bypass_verification.json#L15-L20>)。gather-first避免这项替换，但新增通信及临时激活内存可能很大；**不保证HBM/吞吐改善**。base参数始终是真正TP shard，只有LoRA可复制。

## 给 lead 的 one-native-QKV canary（未在本机执行）

[canary CLI](<larry_bypass_canary.py>) 首先只验一个真实 vLLM native projection，避免一口气装整模后无法归因：

- module：`blocks.0.attn.qkv_proj`
- x `[16,5376]`，A `[64,5376]`，B `[21504,64]`
- native base W `[21504,5376]`，F16约220.5 MiB；默认确定性synthetic base分256行生成，**不是冒充真实checkpoint**。
- 使用真实 `QKVParallelLinear(...,disable_tp=True)`；这只是**TP1单projection canary**，不是部署关闭TP，不创建进程组。
- 可显式给经过独立SHA核验的actual native base shard；仅该projection从grouped source转runtime contiguous。
- 验收内容：推荐two-F.linear oracle、repeat、restore-vs-baseline、base weight前后SHA。任一失败exit1，生成新filename失败回执，不覆盖前次。

```bash
python artifacts/deploy/variants/community/larry_bypass_canary.py \
  --artifact /SERVER/CACHE/minimax_h3_turbo_v4_step600_ema.safetensors \
  --expect-host AUTHORIZED_LINUX_HOST --device DEVICE_ID --rows 16 \
  --acknowledge-fp16-candidate --out /PRIVATE/NEW/larry116_qkv01.json

# 可选追加 actual native BF16/F16 base shard，不猜文件名，不从Mac中转：
# --base-shard /SERVER/CACHE/FL2VA/transformer/model-....safetensors \
# --base-sha256 INDEPENDENT_VERIFIED_SHA256
```

native linear源SHA要求 `094fdf956c35bcfcb44b924a4ff60bb1768285963e4e1ae27f3022dd7e1e852d`，与lead给的当前源及R126 archive相同；版本不同即拒绝并要求重审，不自动绕过。外部 torch/safetensors/vLLM/CANN 环境由lead的授权NPU进程提供；本agent未运行、未连接主机。

## 已加载完整 native 模型的 opt-in 接法

先通过单projection canary，再由专用进程显式安装（不是sitecustomize默认启用）：

```python
from vllm.distributed import get_tp_group
from larry_bypass import TPContext, install

# 真实rank map和拓扑回执由外部实测提供，不能用WORLD默认猜TP组。
group = get_tp_group()
tp = TPContext(tuple(group.ranks), group.rank_in_group,
               topology_receipt="PATH_OR_ID_OF_VERIFIED_PHYSICAL_TOPOLOGY", coordinator=group)
installed = install(model, exact_larry_path, tp=tp,
                    alias="minimax-h3-larry-v4-600-ema-fl2va",
                    precision="fp16-candidate", acknowledge_fp16_candidate=True)
try:
    # 运行显式固定的任务/schedule，检查259个projection的hits；不走FlashGen loader。
    result = run_explicit_native_request()
finally:
    restore_receipt = installed.restore()
```

必须是已加载/已放置的unquantized模型；安装后不要再move/offload/reshard。模型默认 **8卡 DiT TP2+USP4 / encoder TP8**、两组HCCS拓扑继续由主agent执行验证。F32 residual输入若进入LoRA则显式cast到F16，base仍原精度；计数`input_cast_hits`保留，不能声称等于作者BF16计算。

## sampler边界：特别不能混用

[提供的runtime源审计](<activation_runtime_sources.json>) 已确认：native transformer返回**raw positive logits**；native denoise loop先`x0=state+sigma*raw_positive`，再分别按视频/音频sigma走自己的clock。它不是Comfy `(-video, -slope*audio)` contract。

因此：
1. 本bypass安装器**不安装、不触碰sampler**；现有FlashGen filename/rank64/4step DMD loader绝不可当Larry fallback。
2. [standalone Larry sampler](<larry_sampler.py>) 只接它明确要求的video velocity / slope-scaled audio velocity，不能直接接native logits。
3. native请求应显式使用已核Larry **6步默认 / 12与3 shift**对应sigma表，保留自己的raw-positive contract；其`x0/Euler`运算顺序与作者direct Euler是否相同需独立数值审计，不能从“两者数学同式”自动声称逐位相同。也不能对现代ModelSamplingAV再施audio shift。

## Singularity分组审计

固定Comfy源码直接将qkv输出split为连续Q/K/V；其loader仅去`model.diffusion_model.`前缀、检测shape，没有MiniMax grouped-QKV数据转换。固定native Omni loader恰相反：加载native源时grouped→runtime contiguous。因此第一阶段Singularity转换的contiguous→grouped是针对该native loader的正确方向。该结论基于[源码审计](<activation_runtime_sources.json>)，不替代主agent对完整66,280,498,488 B制品的actual projection数值核验。
