# FastH3 V2 八步 T2VA · VSA 离线验证线

**状态：仅离线验证（offline-validation-only）。** 本目录不含权重、不启动服务、不读 NPU、
不下载任何东西，也没有接入现网 `minimax-h3` / `minimax-h3-fasth3`。它做的是
[变体路线图](../../../../docs/h3-910a-variant-roadmap.md) 第二波 D 明确要求的前置工作：
**先验训练对应的 VSA tile/gates、路由、相同参考数值**，再谈 NPU 实现与实机计时。

对应路线图条目：

- 第 16 行：V2 是纯文生 DMD2，**8 次前向、video/audio shift 10/3、训练使用 VSA 80%**。
- 第 32 行：第二波 D 保留 8 次真实前向与 10/3 shift；**无支持时可单列 FastH3 V1 Dense 4 步对照，
  而非关掉 VSA 后把结果当 V2**。
- 第 56 行：蒸馏整模线由 `artifacts/deploy/variants/fastvideo/` 负责，先做 VSA/参考语义的
  离线与单层验证。

本线既有的生产 FastH3 是 **Omni PDD-8 ref2va 稠密导出**（`FastVideo/FastH3-Omni-FP8`）。
本目录服务的是另一个发行版：**`FastVideo/FastVideo-FastH3-8-Step-V2` @
`3da2ddfe1954d9cda4c05b643dc0f26007a655c5`**，契约文件 `fastvideo_inference.json`。
两者不能互相顶替：

| 项 | **V2 8 步 T2VA（本线）** | Omni PDD-8（现网稠密导出） |
| --- | --- | --- |
| task / partition | `t2av` / `fl2va` | `ref2va` |
| 前向次数 | 8（`transformer_forwards=8`） | `pdd_steps=32` 网格，融合后 8 次前向 |
| video / audio shift | **10.0 / 3.0** | 12.0 / 3.0 |
| attention backend | `VIDEO_SPARSE_ATTN_H3` → 服务端 `FASTVIDEO_VSA` | 稠密导出 |
| VSA | sparsity **0.8** / tile **64**（契约固定） | 元数据省略时回落 0.9 / 128 |
| 采样网格 | DMD2 位置 `0.999…0.125, 0.0` | PDD 细网格 32 头 |

> `artifacts/deploy/FASTH3_B_TIER.md` 第 48 行把官方 VSA 写成 0.9 / tile 128 /
> reference keep_rate 0.1；那是 **PDD-8 家族的说明**，也是 pinned PDD 解析器在缺字段时的
> 回落值（`fasth3_checkpoint_pdd.py` 131–132 行）。V2 契约固定 0.8 / 64，服务端流水线
> 的 V2 分支日志也写死 `VSA sparsity=0.8 tile=64`（pipeline 976–978 行）。本线按
> **V2 契约 0.8 / 64** 实现，差异记录在 `upstream_contract.VSA_POLICY_DISCREPANCY`。

## 1. 上游证据与 pin

所有值都来自本仓库已提交的文件，`upstream_contract.verify_pinned_sources()` 会逐个重算
SHA-256，任何漂移都会直接报错：

| 角色 | 文件 | SHA-256 |
| --- | --- | --- |
| V2 契约解析器（转录来源） | [fasth3_checkpoint_pdd.py](../../fasth3/fasth3_checkpoint_pdd.py) | `27f82f2c…b3403d` |
| 服务端 loader 配方 | [pipeline_minimax_h3.py](../../../diagnostics/round137/native_sources/pipeline_minimax_h3.py) | `d6bdeefd…9bd399` |
| DiT 的 VSA gate 接线 | [minimax_h3_transformer.py](../../../diagnostics/round61/source/minimax_h3_transformer.py) | `54e45b10…410d13` |
| `fastvideo_vsa_topk` 语义 | [serve.py](../../../diagnostics/round76/source/serve.py) | `9b9f3434…f10f34` |
| VSA 后端校验 | [diffusion_data.py](../../../diagnostics/round76/source/diffusion_data.py) | `0eeb59c9…6dbf2d` |
| shift 公式（uniform 分支） | [time_request.py](../../../diagnostics/round122/source_support122/time_request.py) | `9bf88041…4691fc` |
| 选型与分工 | [h3-910a-variant-roadmap.md](../../../../docs/h3-910a-variant-roadmap.md) | `71ec282b…7bb8af1` |
| PDD 说明（0.9/128 记录） | [FASTH3_B_TIER.md](../../FASTH3_B_TIER.md) | `66e5e10f…79cf0e9` |

关键行：

- V2 必需元数据：`fasth3_checkpoint_pdd.py:88-98`；V2 基网格：`:38`；V2 发布元数据
  （`partition=fl2va`、`tasks=[t2va]`、`sigma_shift_scales={10,3}`、`base_schedule`）：
  `:140-154`；serving/request 门：`:188-236`；8 步与 10/3：`:238-248`。
- 服务端读取 `model_root/fastvideo_inference.json` → `from_metadata` →
  `check_serving_contract` → `release_metadata()` → `resolve_native_vaes`：
  `pipeline_minimax_h3.py:900-907`；分片 staged 清单（`modular_model_index.json`,
  `fastvideo_inference.json`, `provenance.json`, `transformer/**`）：`:231`。
- `enable_vsa_gates(sparsity=…)` 与 V2 日志行：`:975-979`；蒸馏学生自带 positions 且
  `num_steps = len(positions)-1`：`:1272-1300`；`minimax_h3_time_shift_sigmas(num_steps,
  shift_scale, base_schedule=…)` 按模态各算一次：`:1863-1872`；请求循环跑
  `len(sigmas)-1` 次前向：`:1993`。
- VSA gate：`to_gate_compress = ColumnParallelLinear(hidden → heads*head_dim)`、零初始化、
  `missing_param_init="error"`：transformer `:464-505`、`:1295-1311`；`vsa_h3_sparsity`、
  `gate_compress.unsqueeze(0)`、`vsa_h3_prefix_segments` 进 `attn_metadata.extra`：
  `:614-626`；gate 与 Q 同源行投影：`:683-687`；prefix segments：`:1627`。
- `fastvideo_vsa_topk` = “Number of key/value blocks selected per query block by
  FASTVIDEO_VSA”：`serve.py:748-753`，且只在 `FASTVIDEO_VSA` 下合法：
  `diffusion_data.py:2051-2056`、`:2246-2251`。
- H3 shift 公式：`f_s(u) = s·u / (1 + (s−1)·u)`，`unique_consecutive` 去重，末点补 0：
  `time_request.py:34-70`。

## 2. 精确 V2 契约（12 字段，逐字段 `!=` 校验）

`v2_contract.parse_v2_metadata()` 与 pinned 解析器同样逐字段比较，缺失或多出 PDD 字段都会拒绝：

```json
{
  "model_id": "FastVideo/FastVideo-FastH3-8-Step-V2",
  "schema_version": "fasth3-inference-contract-v1",
  "dmd_denoising_steps": [999, 874, 749, 624, 500, 375, 250, 125],
  "transformer_forwards": 8,
  "video_scheduler_shift": 10.0,
  "audio_scheduler_shift": 3.0,
  "guidance_scale": 1.0,
  "attention_backend": "VIDEO_SPARSE_ATTN_H3",
  "vsa_sparsity": 0.8,
  "vsa_tile_size": 64,
  "task": "t2av"
}
```

派生契约：`partition=fl2va`、`tasks=("t2va",)`、`num_inference_steps=8`、
`sigma_positions=(0.999, 0.874, 0.749, 0.624, 0.5, 0.375, 0.25, 0.125, 0.0)`。

拒绝路径：
`PddContractRejected`（`pdd_steps`/`schema`/`model_type`/`conditioning`）、
`DenseSubstitutionForbidden`（`TORCH_SDPA`/`FLASH_ATTN`/`AUTO`/`SDPA`）、
`ContractViolation`（任意字段、`fastvideo_vsa_topk` 覆盖、LoRA、ring/allgather>1、
非 8 步、非 10/3、guidance≠1、自定义 timesteps/sigmas）。

## 3. 调度：8 段阶梯

基网格是 9 个边界点（8 段 = 8 次真实前向），每段按 pinned 公式施加 shift：
`f_s(u)=s·u/(1+(s−1)·u)`，`s=10`（video）/`s=3`（audio）。数值（15 位校验，测试锁定）：

| 基位置 | video σ (shift 10) | audio σ (shift 3) |
| ---: | ---: | ---: |
| 0.999 | 0.9998999099189271 | 0.9996664442961973 |
| 0.874 | 0.9857884051432440 | 0.9541484716157204 |
| 0.749 | 0.9675752486758817 | 0.8995196156925539 |
| 0.624 | 0.9431680773881500 | 0.8327402135231315 |
| 0.500 | 0.9090909090909091 | 0.7500000000000000 |
| 0.375 | 0.8571428571428571 | 0.6428571428571429 |
| 0.250 | 0.7692307692307693 | 0.5000000000000000 |
| 0.125 | 0.5882352941176471 | 0.3000000000000000 |
| 0.000 | 0.0000000000000000 | 0.0000000000000000 |

两条阶梯都严格递减、都以 0 收尾、都恰好 8 段。

**未验证的调度解释（必须记账）：** pinned 流水线把 release 自带 positions **和** pinned
shift 同时传进 `minimax_h3_time_shift_sigmas`，而仓库内只有该函数的 uniform 分支（它总是
施加 shift）。本线据此把 shift 施加到 release positions 上（`SCHEDULE_SHIFT_APPLIED_TO_
RELEASE_POSITIONS = True`），并用 `SCHEDULE_INTERPRETATION_VERIFIED = False` 明确标注：
在拿到对应版本的 `time_request.py` 或实机 run 前，上表只作“按 pinned 调用形状推导”的
本地结果，不得当作官方数值。备选解释（positions 即最终 σ，shift 只作元数据）记录在
`SCHEDULE_ALTERNATIVE`，未采用。

## 4. VSA：pinned 结构事实 vs 缺失的算子

pinned 证据能确认的结构（`upstream_contract.VSA_STRUCTURAL_FACTS`）：

1. checkpoint 声明 `VIDEO_SPARSE_ATTN_H3`，服务端后端名是 `FASTVIDEO_VSA`；
2. 选择粒度是 **“每个 query block 选多少个 key/value block”**；
3. 固定 top-k 覆盖会被拒，块数由 sparsity（0.8）与 tile（64）在算子内导出；
4. 每个 DiT block 有一个从 Q 同源行投影出的 learned compression gate，形状
   `(tokens, heads, head_dim)`，零初始化，VSA artifact 下权重必须存在；
5. gate 跟随 Q 走 Ulysses all-to-all，使每个 rank 拿到全 packed 序列的本地 head 分片；
6. packed prefix segments 以 `vsa_h3_prefix_segments` 传给后端（“segment-pure prefix
   chunks”）。

**仓库缺的算子**：transformer 第 468 行
`from .attention.fastvideo_h3 import MiniMaxH3VSAImpl` 指向
`vllm_omni/model_executor/models/minimax_h3/attention/fastvideo_h3.py`，该文件没有 vendored。
所以**tile 打分规则、sparsity→块数的取整方式、是否强制保留 query 自身块/参考块、gate 如何
作用到输出**都无法在本仓库内验证（`upstream_contract.VSA_UNVERIFIED`）。

本目录的对策：
- 几何、选择、mask、softmax 全部做成可证明、可测试的纯算术（下面第 5 节）；
- tile 打分留成显式注入：`select_blocks()` 接受任意分数，`reference_tile_scores()` 只是一个
  标注 `REFERENCE_SCORE_UNVERIFIED = True` 的参考策略（block 对之间 mean-pooled scaled QK），
  用于把参考通路跑通，**不是**训练算子，也不能当训练算子的正确性 oracle；
- `vsa_reference.masked_attention()` 只实现 block-sparse masked-softmax 契约（非 causal），
  gate 完全没有被仿造。

## 5. 已验证的数学边界

全部由 `tests/` 的 92 个 stdlib 用例覆盖（`python3 -B -m unittest discover -s
artifacts/deploy/variants/fastvideo/tests`）：

**tile 几何**
- `n_tiles = ceil(seq_len / tile_size)`：4032/64→63、4033/64→64、4000/64→63、1/64→1、65/64→2。
- 每个块非空、按序、恰好覆盖 `[0, seq_len)` 一次（4032/4000/128/7×3 逐行枚举验证）。
- 末块可不满：4000 行时第 62 块 `[3968, 4000)`，长 32；4032 行时 `[3968, 4032)`，长 64。
- `tile_of_row` 边界：63/64/4031 正确，`-1`/`4032` 越界报错。

**块数（sparsity→keep）**
- 63 块、0.8 时：`ceil=13`、`floor=12`、`round_half_up=13`（0.2×63=12.6）。
- 一律夹在 `[1, n_blocks]`；10 块/0.99→1；10 块/0.0→10；1 块/0.8→1。
- 取整方式**未验证**，因此作为显式参数暴露（`VSA_KEEP_ROUNDING_UNVERIFIED`），不假装固定。

**选择**
- 严格递增、去重、在界内、数量正确；`keep` 一致或允许按段 ragged。
- 平局按小 index 优先，结果确定；NaN/±inf 分、空行、非法 keep 一律拒绝。
- `sparsity>0` 却选中全部块 → `DenseSelectionError`（1 块网格视为退化而非稠密替换）。

**mask 与 attention**
- block 路径与独立的 `[seq][seq]` mask 路径逐元素一致：`max_abs_error = 0.0`（tolerance 1e-15）。
- 全选（等价稠密）与 `dense_attention` **逐位相同**（`max_abs_error = 0.0`）。
- 未被任何 query 块选中的 key 块：把其 V 改 +1000，输出**逐位不变**（精确相等）。
- 被选中的 key 块扰动会改变输出。
- 稀疏选择与稠密结果不同（防“恰好退化成稠密还宣称稀疏”）。
- 手算用例：2 块、块内均匀 softmax → 输出为被选 V 行的均值（`mean(0,2)=1`、`mean(10,20)=15`）。
- 单 key 时输出等于该 key 的 V；scale 改变 softmax 分布且与手算权重一致。
- 形状/网格/scale=0 不匹配一律拒绝；稠密选择默认被稀疏通路拒绝，只有显式
  `allow_dense_reference=True`（等价性测试）才放行。
- 段纯净模式：每个 query 行只能看到同段 key（256 行、`(128,128)` 两段逐元素验证）。
- 输出行是 V 的凸组合（落在 V 分量 min/max 之间，1e-12 容差）。

**契约与调度**
- 12 个必需字段逐个删除/改错都被拒；PDD 元数据及其判别字段被 `PddContractRejected` 拒绝。
- 发布元数据与 pinned 流水线 schema 完全一致；ladder 长度、单调性、端点、去重与非法输入全覆盖。

## 6. 910A：失败关闭，绝不回退稠密

pinned 仓库里 910A 只有稠密 TIK/TBE FlashAttention，没有任何 VSA tile-selection 或
compression-gate 算子。因此：

- `upstream_contract.VSA_910A_AVAILABLE = False`；
- `plan_v2_launch(contract, VSA_ON_910A)` 抛 `SparseBackendUnavailable`，消息明确
  “fails closed; it never substitutes dense attention”；
- 该拒绝**不可被配置绕过**：即便传入 `backend_available=True`，910A 记录为不可用就直接拒绝
  （`require_sparse_execution` 只允许降级，不允许升级）；
- 只有在目标上具备“算子 SHA-256 + gate 权重接线验证 + 参考数值一致性验证 + 现场证据”四项
  （`SparseBackendCapability`）才可能产出 plan；任何一项缺失都拒绝；
- `DenseSubstitutionForbidden` 拒绝稠密 backend；`refuse_dense_label()` 拒绝把 dense 跑批
  标成 V2；路线图允许的替代是**另立 ID 的 FastH3 V1 Dense 4 步对照**，本线不伪造其契约
  （`dense_control_guidance()` 只记录边界与理由）。

## 7. 产物与运行

| 文件 | 作用 |
| --- | --- |
| [upstream_contract.py](upstream_contract.py) | pinned 证据表 + `verify_pinned_sources()` + 结构事实/未验证清单/910A 状态 |
| [v2_contract.py](v2_contract.py) | V2 契约解析、serving/request 门、shift 调度、keep 推导、provenance 校验、sparse 执行门 |
| [vsa_tiles.py](vsa_tiles.py) | tile 几何、确定性选择、mask、段布局与段纯净限制 |
| [vsa_reference.py](vsa_reference.py) | 纯 Python 参考 masked attention、mask 交叉验证、golden case、比较器 |
| [v2_launcher.py](v2_launcher.py) | 只读私有 loader（仅 JSON 元数据）+ 计划式 launcher + fail-closed 能力门 |
| [fixtures.py](fixtures.py) | 由 pinned 契约转录的 V2 元数据 fixture 与 PDD 反例、metadata-only checkpoint 目录 |
| [golden_export.py](golden_export.py) | 导出 host 侧对照用 golden JSON |
| [make_manifest.py](make_manifest.py) → [manifest.json](manifest.json) | 文件 SHA/字节、pinned 源校验、未验证项、非声明 |
| [tests/](tests/) | 92 个 stdlib 用例 |

```bash
# 全部离线测试（本机 Python 3.14.0，无 numpy/torch）
python3 -B -m unittest discover -s artifacts/deploy/variants/fastvideo/tests

# 导出 host 对照 golden（默认 256 行 / 64 tile / sparsity 0.8 → keep=1）
python3 artifacts/deploy/variants/fastvideo/golden_export.py --out /tmp/vsa_golden.json

# 910A 上的计划式启动预期失败（这是正确行为）
python3 - <<'PY'
import sys; sys.path.insert(0, "artifacts/deploy/variants/fastvideo")
import v2_contract as v2, v2_launcher as launcher, fixtures
contract = v2.parse_v2_metadata(fixtures.v2_metadata())
launcher.plan_v2_launch(contract, launcher.VSA_ON_910A)
PY
# -> v2_contract.SparseBackendUnavailable: ... fails closed; it never substitutes dense attention.

# 重新生成 manifest（源文件定稿后）
python3 artifacts/deploy/variants/fastvideo/make_manifest.py
```

私有 loader 只接受已 staged 的本地目录（`modular_model_index.json`、
`fastvideo_inference.json`、`provenance.json`、`transformer/`），只读 JSON，不读权重、
不联网；`provenance.json` 必须 pin `hf://MiniMaxAI/MiniMax-H3@<revision>`，否则拒绝。
V2 需要的两个 VAE 组件（`FL2VA/video_vae`、`FL2VA/audio_vae`）只记录为“需在持有权重的宿主
staging”，本线不下载。

## 8. 未验证项 / 下一道门

1. **`fastvideo_h3.py` 未 vendored**：tile 打分、sparsity→块数取整、强制保留规则、
   gate 作用方式都未验证（第 4 节）。这是本线所有数值结论的硬边界。
2. **调度解释未验证**：shift 是否施加到 release positions 上，需对 exact 上游
   `time_request.py` 或一次实机 run 确认（第 3 节）。
3. **契约是转录不是原件**：仓库无上游 `fastvideo_inference.json`；本目录的 12 字段来自
   pinned 解析器的 `REQUIRED` 比较值，若上游文件另有附加字段，需按上游解析器行为补齐。
4. **无 host 执行**：没有 NPU/CANN/torch 运行，没有时延、显存、出片或质量数字；
   `plan_v2_launch` 只产出计划（`planned=True, executed=False, weights_read=False`）。
5. **无 NumPy/Torch**：参考实现是纯 Python（本机实测两者都未安装），host 对照用
   `golden_export.py` 的 nested list 即可；参考通路与训练算子的一致性仍需实机比对。
6. **PDD 对照口径**：现网 FastH3 Omni 的 FP8→FP16 dense 证据不能当作 V2 速度/画质；
   本线不产生任何可比时延。

按 AGENTS.md，稀疏注意力/减步/蒸馏默认未授权；本目录只是**离线候选证据**，不改变生产
服务、不改变原模型 49 次前向验收口径，也不构成新的 OpenDirector 可用模型。

## 9. 非声明

不读/不下载/不转换任何权重；不做主机、NPU、CANN、torch 执行；不声称任何时延、吞吐、
显存或画质结果；不修改现网服务与生产 FastH3 代码；没有 GitHub 写操作（本会话无
GitHub 认证/网络写权限，仅在本地保留证据）。