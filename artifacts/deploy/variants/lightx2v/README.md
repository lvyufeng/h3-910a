# LightX2V FL2VA Turbo 变体（只读审计 + 可执行请求守卫）

两个**独立可选档**的契约实现、独立 oracle 与请求守卫。不是原生模型修改：不改现网、不改共享
安装的 `vllm-omni`/`vllm` 源码、不进入 49 次前向验收口径、不启动任何服务。

> **状态：可运行的 CPU 候选（runnable candidate），不是已验收部署。** 现在有真正执行张量
> 运算的 composer：读真实 13 分片、按已验证的行布局合并、显式 BF16→FP16、FP32 岛原样保留、
> 写新 trunk（源只读、拒绝覆盖、staging+原子发布、可选 zip）。没有运行时就**不**宣称可服务；
> 进程启动仍由 staging 负责人执行，本目录只产出可验证的 trunk 与确切命令。
> 本地无 torch 时 composer 走 numpy 同构路径（算术一致），有 torch 时走 `TorchBackend`。

## 1. 已验证的 v1.2 真实契约（来自 ts-134 头部 + 上游 pin）

| 项 | 值 | 来源 |
|---|---|---|
| 制品 SHA-256 | `4c94278f9207209c193efd489e89c992d225e3fb3986c3658cf992c1e51f7b39` | 头部实测 |
| 主分支 | **312** 对 rank-128 / alpha-128 | 头部实测 |
| AdaLN 分支 | **51** 对 rank-16 / alpha-16，位于 `transformer_blocks.{0..49}.adaln_proj.linear` + `norm_out.linear` | 头部实测 |
| `.alpha` 张量 | **363** 个，**rank-0 `[]`**、dtype **BF16**，逐个解码为 128（主分支）/ 16（AdaLN），ts-134 已核对全部一致 | 头部实测 + stdlib 解码 |
| 原生 QKV 行布局 | **按 head 分组**：`[q128,k128,v128] × 56 heads`；运行时才重排为连续 `[Q_all,K_all,V_all]` | `round124/NPU_transformer_before124.py` L220-265、L1390 |
| 采样契约 | 8 前向 / 9 sigma 点，video shift **12**，audio shift 3 | 上游 loader rev `8656334235` |
| 原生布局 | HF index `model.safetensors.index.json`；`blocks.N.attn.qkv_proj.weight` `[21504,5376]`；`blocks.N.mlp.fc1.weight` `[28672,5376]` **gate-first** | 轮次 122 base 头部 |
| 尺寸 | hidden 5376 / attn 7168 / ffn 14336 / time-embed 2688 | 上游常量 |

312 = (50 transformer blocks + 2 token-refiner blocks) × 6 targets，与上游
`_TURBO_EXPECTED_RAW_TARGETS` 完全一致。

## 2. 决策：离线 compose + 独立 oracle，**不做** v0.30 私有 overlay

两条路线都评估过：

* **私有 overlay（改 v0.30）**：无法在本仓库验证。v0.30 的 `lora.py` 是服务器文件，overlay 必须
  盲改混合 rank buffer、逐 target alpha、fc1 gate/up 交换与 v1.2 的 shift 覆盖四件事；任何一件写错
  都只会产出错误视频而不报错。**不做**。
* **离线 compose（合并进分片）**：所需输入现在全部 pin 住（张量名、形状、rank、alpha、行分组），
  所以映射数学可以在本机证明。**选它**，并配独立 oracle 做前置正确性门。

上游 mapping 不再是猜测（`_TURBO_WEIGHTS_MAPPER` 逐条转写）：

```
transformer_blocks.N.attn.to_q/to_k/to_v  -> blocks.N.attn.qkv_proj.weight  **按 head 分组**：head h 的 q/k/v 各占 [h*384, h*384+128) / [+128] / [+256)，共 56 段
transformer_blocks.N.attn.to_out.0        -> blocks.N.attn.out_proj.weight   1:1
transformer_blocks.N.ff.net.0.proj        -> blocks.N.mlp.fc1.weight         B 先 swap(value,gate)->(gate,value)，再拆 gate[0:14336] up[14336:28672]
transformer_blocks.N.ff.net.2             -> blocks.N.mlp.fc2.weight         1:1
transformer_blocks.N.adaln_proj.linear    -> blocks.N.adaln_proj.linear      1:1，无行重排
norm_out.linear                           -> final_layer.adaln_proj.linear   1:1，无行重排
token_refiner.refiner_blocks.N.*          -> token_refiner.blocks.N.*       同上
```

**fc1 gate-first 已证**：`load_weights` 里 native 档取 `gate, up = first, second`，Diffusers 档才用
`swap_halves`；上游 LoRA loader 也把 B 的 (value, gate) 交换成 (gate, value)。
**qkv 分组已证**：`_reorder_grouped_qkv_to_qkv(weight, num_query_groups=56, heads_per_group=1,
head_dim=128)` 把 checkpoint 的 `(56, 384)` 视图按 `[128,128,128]` 拆开再拼成连续
`[Q_all|K_all|V_all]`。因此合并时 adapter 的 q 行必须**按 head 散射**到 56 段，写成连续
`[0:7168]` 是错的。本目录用「分组→打包→回写」三角色 round-trip 断言了这一点，并显式对比了
连续写法的错误结果（`tests/test_integration_v12.py`）。

## 3. 文件

| 文件 | 作用 |
|---|---|
| `variant_contract.py` | 公开 alias、文件名、SHA、步数/shift/alpha/rank、已核实的 AdaLN 键名与 312/51 计数 |
| `upstream_contract.py` | 上游 rev `8656334235` + round-124 源码的 pin：尺寸、target 集合、mapper、**按 head 分组行映射与置换**、**FP32 岛枚举**、shift 覆盖、alpha 默认 |
| `oracle.py` | **独立 oracle**：按 header facts 校验 312+51 完整清单/形状/rank/alpha/文件名，并产出离线 compose 计划（含 FP32 岛与未证项） |
| `request_guard.py` | **可执行请求守卫**：缺 model/lora/steps/shift 一律拒绝，防止静默回落 49 步或适配器未激活 |
| `inspect_artifact.py` | 制品守卫（fail-closed）+ 请求参数校验 |
| `premerge.py` | 只读合并审计（`--apply` 硬禁用） |
| `runtime_probe.py` | 仅服务器：已部署 runtime 是否认识该制品 |
| `safetensors_header.py` | 纯 Python 只读头解析 / 流式 SHA / BF16 解码 |
| `preflight_variant.sh` | 只读 preflight，恒 exit 2，列出 G1–G5 未实现门槛 |
| `compose.py` | **可执行 CPU composer**：真实张量合并、按 head 分组散射、fc1 gate/首、显式 BF16→FP16、FP32 岛原样、staging/原子发布/zip 归档 |
| `schedule.py` | 调度：镜像上游 `time_request.py` 的 float32 `linspace+shift+clamp`，8 步→9 点、shift 12/3；不发明 `base_schedule` |
| `precision_audit.py` | **精度审计**：量化「FP32 加法合并 + F16 存储」与「运行时 LoRA」两条不同算术路径的差异，绝不断言不可区分 |
| `launch_contract.py` | 专用进程契约：环回、专用端口（拒 9198）、显式 VARIANT_ID、DLO=0、无 offload、请求必须过守卫 |
| `tests/` | **106** 个测试（1 skip = 本机无 torch；TorchBackend 与 numpy 的等价用例需在 staging 上跑） |

## 4. 用法（全部只读）

```bash
cd artifacts/deploy/variants/lightx2v
python3 -m unittest discover -s tests                    # 66 passed

# A. 制品 + compose 正确性（服务器上跑；header 只读，不装载权重）
python3 oracle.py --alias minimax-h3-turbo-fl2va-8-v12 \
  --artifact /home/…/minimax_h3_fl2v_turbo_8step_v1.2_768p_bf16.safetensors \
  --base /home/…/MiniMax-H3/FL2VA/transformer/model-00001-of-000NN.safetensors \
  --json /tmp/v12.oracle.json
#   exit 0 = 全部通过；2 = 契约违规；3 = 还有未证项（当前 qkv 行序 → 预期 3）

# B. 请求守卫（服务端中间件可直接 import enforce()）
python3 request_guard.py --alias minimax-h3-turbo-fl2va-8-v12 --request req.json
```

请求必须显式带齐（缺任一项即 exit 2，不回落）：

```json
{"model":"minimax-h3-turbo-fl2va-8-v12","task":"fl2va",
 "num_inference_steps":8,"flow_shift":12,"audio_flow_shift":3,
 "lora":{"name":"h3-turbo-v1.2","path":"/models/minimax_h3_fl2v_turbo_8step_v1.2_768p_bf16.safetensors","scale":1.0}}
```

## 4.5 可执行 composer（流式，为 66G staging 设计）：命令、产物、缺失依赖

硬性不变式（每条都有对应测试）：

| 不变式 | 实现 |
|---|---|
| 不整读 shard / 不整读 fused 权重 | 行块流式：`ROW_BLOCK=64`，逐块 `B_eff[pick] @ A` + 逐块 f16 编码 + 流式写分片；`peak_row_block` 写入回执 |
| 先验真再碰输出 | `inspect_artifact`（锁定 SHA + 清单）在任何路径创建前运行；失败即拒 |
| 回执先于发布 | `compose_receipt.json` 写进 staging，再 `os.replace` 原子发布 |
| 未知/非法 base dtype | 计算张量必须 BF16/F16；12 个 FP32 岛必须确实 F32；否则拒绝 |
| 下溢为 inf | 每次 downcast 检查 `isfinite`；BF16 中 >65504 的值拒绝而不是写成 inf |
| zip 安全 | 拒绝已存在 zip、拒绝 zip 落在源树或输出 trunk 内；写 `.partial` 后原子改名 |
| 索引完整性 | 计划目标必须恰好在一个分片内且与 `weight_map` 一致；缺失/重复拒绝 |
| 输入只读 | 仅 `rb` 打开；不 copy/chmod 进输入；输出/zip/staging 均在源树外 |
| 不打印继承 launcher | 只输出 settings + `SERVING_ENTRYPOINT=runtime/serve_h3_variant.sh`（staging owner），**绝不**出现 `omni-serve-910a.sh` |


```bash
cd artifacts/deploy/variants/lightx2v

# 服务器上（唯一会写盘的模式）：合并出新的 trunk
python3 compose.py --alias minimax-h3-turbo-fl2va-8-v12 \
  --model /home/…/MiniMax-H3 \
  --lora  /home/…/minimax_h3_fl2v_turbo_8step_v1.2_768p_bf16.safetensors \
  --out   /home/…/MiniMax-H3-turbo-8-v12 \
  --backend torch --apply --zip /home/…/trunk-8-v12.zip \
  --json  /home/…/compose-8-v12.json

# 校验该 trunk 的启动契约（不启动任何进程）
python3 launch_contract.py --alias minimax-h3-turbo-fl2va-8-v12 \
  --model-dir /home/…/MiniMax-H3-turbo-8-v12 --port 28471 \
  --request /home/…/request-8step.json --json /home/…/launch.json
```

产物：新 trunk（13 个同名分片、`FL2VA/model_index.json` 带上该 flavor 的
`sigma_shift_scales`、其余组件以只读符号链接复用）、`compose_receipt.json`、可选 zip。
启动契约只输出 **settings**（不含任何继承启动器）：

```
MODEL=… HOST=127.0.0.1 PORT=28471 DTYPE=half TASK_TYPE=fl2va DLO=0 HSDP=1 HSDP_SHARD=8 \
  OFFLOAD_CONFIG= LORA= VARIANT_ID=minimax-h3-turbo-fl2va-8-v12 \
  SERVING_ENTRYPOINT=runtime/serve_h3_variant.sh (staging owner)
```
真正的入口由 staging 负责人提供的 `runtime/serve_h3_variant.sh` 实现；本目录既不启动也不引用旧 profile。

**缺失依赖（本机无法完成的部分）**：服务器上的 `torch`（CPU 即可）+ 13 分片 base + 已下载的
LoRA；本机仅有 numpy，故 `TorchBackend` 用例被 skip，`--backend torch` 未在本机执行过。
**运行时未参与**：没有私有 910A runtime、没有 NPU、没有启动服务，因此这是候选产物而非验收。

## 4.6 精度：两条算术路径不同，给出数值而非断言

`precision_audit.py` 对比（相同输入、storage=F16，256×256、rank16）：

| 指标 | F16 存储 | BF16 存储 |
|---|---:|---:|
| 合并权重被舍入的元素数 | 65528 / 65536 | 65535 / 65536 |
| 权重最大绝对差 | 1.13e-3 | 3.9e-3 |
| **输出最大绝对差** | **2.30e-2** | **1.54e-1** |
| 输出最大相对差（|y|>1e-3·max） | 9.4e-2 | 3.9e-1 |

结论必须这样表述：**compose 的「FP32 加法 + F16 存储」与运行时 LoRA 的「不物化、激活态加低秩项」
是两条不同算术路径，逐位不同，绝不声称不可区分**；上表是在声明容忍度下的量级参考。
测试里用 `assert_bounded(abs_tol, rel_tol)` 显式声明容忍度，并有一个用例故意用 1e-12 容忍度
断言会失败，防止把"通过"误读成"等价"。

## 5. 精度岛（按源码枚举，不靠假设）

FP32 岛由 `MINIMAX_H3_FP32_PARAM_NAMES` **显式枚举**（`round124/NPU_transformer_before124.py`
L155-171，已部署版本）：`video_patch_proj`、`audio_patch_proj`、`time_embedder.proj_in/proj_out`、
`final_layer.video_out/audio_out`（各 weight+bias，共 12 条），外加 buffer `rope.inv_freq`。

**`blocks.N.adaln_proj.linear` 与 `final_layer.adaln_proj.linear` 不在其中**：ts-134 旧参考的
raw base 这两个位置是 **BF16**。此前"51 个 AdaLN FP32 岛"的写法是错的，已纠正。

因此 `oracle.compose_plan` 的规则是「**测量**而非假定」：
- 每个合并目标从 base header 读实际 dtype，输出 `observed_dtypes` 与 `fp32_declared_by_header`；
- 断言 adapter 目标与 12 个 FP32 岛**零交集**（`adapter_targets_overlapping_fp32_islands` 必须为空）；
- 合并目标只接受 compute dtype（raw ts-134 参考 BF16 / 910A 转换 FP16），出现 FP32 或其他
  直接判 `merged_target_dtype_unexpected`；
- FP32 岛本身不被本工具读写，谈不上"压窄"。

> 关于"额外实验性 FP32 精度"的讨论：那只是**候选设想**，本目录**没有**在 NPU 上实现或验证，
> 不得表述为已实现。

## 6. 当前部署精度门（尚未对外可用）

- 真实 Turbo4／8 已完成 SHA 与 header 核对。4 步是 624 个 BF16 因子（312 对），没有逐对 alpha，原文件 metadata `alpha=128`；v1.2 有 363 对和 363 个标量 alpha。不能用默认 8。
- 真 910A 已测完整 Q 投影 [7168,5376]、32 行合成输入，离线合并后 FP16 与动态低秩计算 FP16 的 **109,484/229,376（47.73%）Half 字不同，max_abs=0.001953125**。这不是整模画质或可接受失真范围；离线合并作为独立候选保留，禁止说与动态 LoRA 等价。详见 [#22 实机回执](https://github.com/lvyufeng/h3-910a/issues/22#issuecomment-7288093758)。
- [隔离启动入口](../../../../runtime/serve_h3_variant.sh)和 [HTTP/采样守卫](../common/patch_private_omni.py)只用于获准主机和明确候选。未验证全层、8 rank、无 weight offload 的模型运行、实际 4/8 NFE、成片音轨和盲评，不能注册生产服务。下一道是动态混合 rank 绑定（或者给离线合并方案单列实证并经用户认可）。