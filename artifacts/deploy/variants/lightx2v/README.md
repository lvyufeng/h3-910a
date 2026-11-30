# LightX2V FL2VA Turbo 变体（只读审计 + 可执行请求守卫）

两个**独立可选档**的契约实现、独立 oracle 与请求守卫。不是原生模型修改：不改现网、不改共享
安装的 `vllm-omni`/`vllm` 源码、不进入 49 次前向验收口径、不启动任何服务。

> **状态：仍不可启动。** 本目录不含启动入口（上一版 `launch_variant.sh` 已删除），也不写
> 服务器、不下载权重、不接触 NPU。映射、精度与请求三方面的**可验证部分**已落地并测过；
> 未证的部分被显式判为 exit 3，而不是当作通过。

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
| `tests/` | **66** 个合成测试 |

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

## 6. 仍未完成（不得宣称 supported）

1. **qkv 行序未在硬件上证明** —— oracle 因此恒 exit 3；须以「同一 8 步请求，离线合并档 vs 运行时
   适配器档」输出等价性验证，通过后才能解锁合并。
2. **真实文件未跑过 oracle**：本机无权重，SHA/清单/形状只在逻辑与合成 facts 上验证。
3. **服务端未接入**：`request_guard.enforce()` 是纯函数，尚未挂到任何网关（不在本任务范围）。
4. **G1–G5 仍全部未实现**：no-offload resident 档、独立端口、显式变体 ID 路由、schedule 来源、
   适配器激活保证。
5. **TP2+USP4 显存未证明**；**质量/音画未评估**（LightX2V 自家 roadmap 仍列画质为待改进）。
6. **4 步 v1.0 未做头部复核**：本轮只复核了 v1.2 的 312/51；4 步档记为未复核。

按 `AGENTS.md`，蒸馏档默认未授权；本目录是用户已批准的**独立可选档实现（审计 + 守卫阶段）**，
不构成对原生口径的任何修改，也不代表验收通过。