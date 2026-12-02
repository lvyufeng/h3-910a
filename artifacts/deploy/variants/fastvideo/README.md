# FastH3 V2 八步 T2VA · VSA 算子离线复现线

**状态：已核验 V2 的 14 个实际 BF16 trunk shards；已在真 910A 跑过小形状 VSA+gate 算子诊断。** 本目录不含权重，也不启动服务。新增 [组件 preflight](v2_stage_contract.py) 比对 65 个不可变 encoder/processor/tokenizer/VAE 对象，并保留公开 VAE resolver 的原始行为；它不冒充生产 provider。新增 [显式临时内存预算的 Torch 实现](vsa_910a_stream_candidate.py) 保留稀疏主项与全块 gate，尚不等于生产 910A VSA provider、全模型推理或延迟验收。它服务 [变体路线图](../../../../docs/h3-910a-variant-roadmap.md) 第二波 D：先验训练对应的 VSA tile/gate、分头路由与参考数值，再做 NPU 大形状实现和整片验收。

本线服务的是 **`FastVideo/FastVideo-FastH3-8-Step-V2` @
`3da2ddfe1954d9cda4c05b643dc0f26007a655c5`**（纯文生 8 步 DMD2，T2VA，video/audio shift
10/3，训练使用 VSA 80%），**不是**现网 Omni PDD-8 Ref2VA 稠密导出（`FastH3-Omni-FP8`，
pdd_steps 32 / shifts 12-3 / tile 128）。

| 项 | **V2 8 步 T2VA（本线）** | Omni PDD-8（现网） |
| --- | --- | --- |
| task / partition | `t2av` / `fl2va` | `ref2va` |
| 前向次数 | 8（`transformer_forwards=8`） | `pdd_steps=32` 网格，融合后 8 次 |
| video / audio shift | **10.0 / 3.0** | 12.0 / 3.0 |
| attention | `VIDEO_SPARSE_ATTN_H3` → `FASTVIDEO_VSA` | 稠密导出 |
| VSA | sparsity **0.8** / tile **64** | 0.9 / 128（P2 multi-region） |

## 1. 已证明的公开源（精确 revision + 完整性）

| 源 | 位置 | 完整性 |
| --- | --- | --- |
| vLLM-Omni | `vllm-project/vllm-omni` @ **`8656334235dcd1c034dc61443fbcf6e3c4550ce3`**（路线图 pin 的公开 revision） | 12 个文件逐字节落盘，**重算 git blob SHA-1 与 GitHub contents API 一致**，SHA-256 记录在 [PROVENANCE.json](upstream_vllm_omni/PROVENANCE.json) |
| VSA 算子 | `.../models/minimax_h3/attention/fastvideo_h3.py`（blob `1c1af46a829f`，15220 B） | 同上，vendored 于 [upstream_vllm_omni/](upstream_vllm_omni/) |
| 调度实现 | `.../sched/sigma_schedule.py`（blob `7eb3ed38c7ab`）+ `.../models/minimax_h3/time_request.py`（blob `cf7f1ad40d6a`） | 同上 |
| V2 契约 | `.../models/minimax_h3/fasth3_checkpoint.py`（blob `920297333580`，15222 B） | 同上 |
| kernel | **`fastvideo-kernel==0.3.4`**（被上述 vLLM-Omni 的 `[vsa]` extra 精确 pin；PyPI sdist `sha256=e6c3fb2d…79ef5c`，42,481,496 B） | 下载一次核对 sdist sha256 后仅抽取 3 个 Python 文件，vendored 于 [upstream_fastvideo_kernel/](upstream_fastvideo_kernel/) |

复现：`python3 -B -c "import sys;sys.path.insert(0,'artifacts/deploy/variants/fastvideo');import upstream_contract as u;print(u.verify_vendored_upstreams())"`。
任何 vendored 文件漂移都会直接报错。由于公开 V2 导出**不带 `provenance.json`**，pinned adapter
回落到兼容 pin `FASTH3_V2_NATIVE_VAE_REVISION = 9bfb6693f2cf6de171db46d1aa586f67d773a1da`
（本线同样支持显式 provenance，见 `v2_contract.resolve_v2_native_vaes`）。

## 2. 精确 V2 契约（pinned `fasth3_checkpoint.py` 逐字段 `!=`）

`model_id`、`schema_version=fasth3-inference-contract-v1`、
`dmd_denoising_steps=[999,874,749,624,500,375,250,125]`、`transformer_forwards=8`、
`video/audio_scheduler_shift=10.0/3.0`、`guidance_scale=1.0`、
`attention_backend=VIDEO_SPARSE_ATTN_H3`、`vsa_sparsity=0.8`、`vsa_tile_size=64`、
`task=t2av`。派生：partition `fl2va`、tasks `[t2va]`、8 次前向、`vsa_ref_policy=None`、
`vsa_ref_keep_rate=None`、不允许请求级 LoRA。

`pdd_steps`/`schema`（PDD 判别键）/`model_type=ref2va`/`conditioning` 出现即
`PddContractRejected`；稠密 backend 即 `DenseSubstitutionForbidden`；`fastvideo_vsa_topk`
固定覆盖被拒。pinned serving check 还会在启动时解析 VSA provider 并调用
`require_fastvideo_sparse()`（tile 64）。

## 3. 调度：源码证明的 9 边界 / 8 段

pinned `time_request._time_shift_sigmas` 在给定 `base_schedule` 时直接委托
`DMD2SigmaSchedule.from_positions(base_schedule).shifted_sigmas(shift)`，后者为：

```
shifted_sigmas = [ s*u / (1 + (s-1)*u) for u in base_schedule ]
```

校验：有限、首项 ∈ (0,1]、末项 == 0.0、严格递减、shift > 0；不 dedupe、不补尾项。
本线据此计算（15 位锁定，测试校验）：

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

## 4. 算子数学：逐项源码证明

**几何**（`fastvideo_h3.py::_get_h3_tile_metadata`，tile64 分支）
- prefix segments 按 64 元素切块（末块可为余数）；目标视频按 **3-D (4,4,4) 立方块**切分；
  打包顺序 = prefix ++ video；`non_pad`/`untile = non_pad[argsort(partition)]` 做填充与
  行序恢复；`partition` 必须覆盖每行一次。

**tile 分数**（`mean_pool_tiles` + `MiniMaxH3VSAImpl`）
- Q/K 各自按块 **mean pooling**（上游 FP32 累加、零填充），
  `scores = q_pool @ k_poolᵀ * softmax_scale`（`head_dim^-0.5`），形状 `[B,H,blocks,blocks]`。

**块选择**（`_build_h3_region_block_map`）
- 每个 region `count = max(1, min(ceil(rate*(end-start)), end-start))`；
  V2 的 `rate = 1 - sparsity = 0.2`（`vsa_h3_ref_keep_rate=None` 使 ref rate 等于 target
  rate；若给定则上游做 `1-(1-ref)` 归一化）。
- 视频区按 tile 分数取 top-`count` 个 key block；**所有 query block 都保留全部 prefix key
  block**，且 **prefix query block 对所有 key 全保留**。
- `torch.topk` 平局顺序上游未定义；复现固定取较小块号。

**注意力**（fastvideo-kernel 0.3.4 Triton forward）
- 每个 query block 只对“选中 key block 的有效行”做 softmax；`variable_block_sizes` 决定每块
  有效行数，越界列以 `-inf` 屏蔽；无额外 causal/attention mask；BF16 点积 + FP32 累加 +
  `exp2` 缩放。

**learned compression gate**（`MiniMaxH3VSAImpl`，V2 必需）
- `compressed = softmax(scores, dim=-1) @ v_pool`（**对全部 block 稠密**，包括未选中的）；
- 每个 query block 的每一行输出再加 `gate[row] * compressed[query_block]`；
- `to_gate_compress` 是 checkpoint 必需参数（`missing_param_init="error"`）。

**结论（对上一版参考的修正）**：V2 的“稀疏”只作用于 block-sparse attention 主项；压缩 gate
的残差项对全部 block 稠密。因此“未被选中的视频块完全不贡献输出”只在 **无 gate / gate=0**
的稀疏核上成立；带学习 gate 的真实 V2 输出会随未选中块的 V 改变。复现已按此修正并测试。

## 5. 已验证的数学边界（116 个 stdlib 用例）

[tests/](tests/)：`python3 -B -m unittest discover -s artifacts/deploy/variants/fastvideo/tests`

- **几何**：`(3,5,5)→video sizes (48,12,12,3)`；`(5,5,5)` 8 个边块
  `(64,16,16,4,16,4,4,1)` 求和 125；`(8,8,8)` 全 64；prefix `(10,70)→(10,64,6)`；
  `untile` 与 `partition/non_pad` 互逆、覆盖每行一次；非法 tile=128 / 非 3D / 空 prefix /
  sparsity 越界全部拒绝。
- **V2 默认计划**：prefix `(128,)` + video `(8,8,8)` → prefix_blocks 2、video_blocks 8、
  logical 10、topk `ceil(0.2*8)=2`、rows 640、padded 640。
- **keep 规则**：`ceil(rate*n)` 钳位 `[1,n]`；8 块/0.8→2；63 块/0.8→13；64 块/0.99→1；
  64 块/0.0→64；ref_keep_rate=0.1 → 归一化后 0.1。
- **块选择**：prefix key 对每个 query 全保留；prefix query 全保留；视频 query 恰好 topk；
  全等分数时确定性取较小块号。
- **attention**：单视频块（全选）与稠密注意力一致（≤1e-12）；无 gate 时未选中视频块 V 加
  1000 后该查询块输出逐位不变（精确）；带 gate（=1）时同一 block 每行差值恒等于该块
  compressed 向量、且未选中块变化会改变输出；稀疏路径与独立“稠密行 mask”参考在完整/边块
  两种几何下均 ≤1e-12。
- **gate**：gate=0 与无 gate 逐位相同。
- **契约/调度**：12 字段逐删除/改错拒绝；PDD 判别拒绝；strict DMD2 校验（重复/首项 0/末项
  非 0 拒绝）；8 段、两条阶梯数值 15 位锁定；顶层 fail-closed 与不可绕过性不变。
- **来源一致性**：replay 测试直接断言 vendored `fastvideo_h3.py` 含
  `mean_pool_tiles`/`math.ceil(rate * (end - start))`/`torch.softmax(scores, dim=-1)` 等
  片段，Triton kernel 含 `variable_block_sizes`/`-inf`/`q2k_num`，调度源码含
  `shift * u / (1 + (shift - 1) * u)`；PROVENANCE commit/version/sdist sha256 对齐。

**复现的边界**（不是语义未知，而是数值/后端差异）：Triton 是 BF16+FP32 累加 + exp2，复现是
双精度；`torch.topk` 平局未定义；FlashInfer tile64 与 FastVideo Triton 的 mask 相同但数值
不同；复现只覆盖 B=1、Sq=Skv、单 packed document。

## 6. 910A：官方路径就是稠密 SDPA，绝不能标成 V2

- pinned V2 `check_serving_contract` 在 worker 设备上解析 VSA provider 并调用
  `require_fastvideo_sparse()`（tile 64）；`fastvideo-kernel` 0.3.4 是 CUDA/Triton 产物，
  `validate_available` 要求 Linux/CUDA 预编译 wheel。
- pinned 算子的 **`forward_npu` 就是普通稠密 SDPA**，且不会执行 H3 的 gate 残差，因此即使
  绕过启动检查，NPU 上跑出来的也不是 V2 算子。
- [`v2_native_backend_proof.py`](v2_native_backend_proof.py) 在公开 pin 的实际 packer、branch 和注意力方法上复现 impl-only 仍生成 padding mask；CPU fixture 配对 backend 和 impl 后，实际调用有预算 VSA+gate，切除 Q/K/V/gate 尾部并恢复零行。仅检查 50 个合成 gated 主块的绑定、不改文本 refiner；不是 50 层 forward、真实 TP 或已注册后端。 [本地 VAE resolver](v2_local_vae_handoff.py) 只渲染最小源码 overlay；已用合成资产验证 18+13 路径、摘要和失败不转下载，未安装到真实 worker。
- 本目录的 `plan_v2_launch(contract, VSA_ON_910A)` 仍抛 `SparseBackendUnavailable`，
  不可被配置升级；`DenseSubstitutionForbidden` 拒绝稠密 backend；`refuse_dense_label()`
  拒绝把 dense 标成 V2。路线图允许的替代是**另立 ID 的 FastH3 V1 Dense 4 步对照**，
  本线不伪造其契约（`dense_control_guidance()` 只记录边界）。

### 832×480／124 帧对应序列：CPU 单块诊断

按公开 packer 与配对 CPU 实现实际运行 **14,893 有效／14,912 对齐行**的单个 synthetic attention 块；
7 个 D128 head 只取 TP8 单 rank 的形状，不代表设备分片或通信。19 行 suffix 的 Q/K/V/gate
全部改成 NaN 后，输出逐位不变，尾部仍为正零。8 个 prefix tile、280 个 video tile、每视频
query tile 留 56 个 video tile；gate 仍使用全部池化块。没有全序列稠密矩阵。

旧实现给所有 query chunk 分配全局最大 tile 高度，planner 却按局部高度收费，回执又漏计
query padding。现按 chunk 的实际矩形分配、校验并计数。**63,239,311 B** 是最大单 chunk
临时量估计，不是 allocator 实测峰值或全进程预算。抽验 12 行 × 7 head 的独立 FP64 参考：
按 Half 舍入顺序比较仍有 **12／10,752 字不同**，不放行 910A 数值门。

默认回归保持短序列；以 CPU Torch/NumPy 显式复现此单块和 NaN A/B（有进程预算）：

```bash
H3_V2_CPU_FULL_832=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  timeout --signal=TERM --kill-after=10 150 python3 -B -m unittest discover \
  -s artifacts/deploy/variants/fastvideo/tests -p 'test_v2_native_backend_proof.py' -k full_832_geometry -v
```

详见[回执](../../../../docs/h3-910a-native-cpu-handoffs.md)。该用例不运行真实 gate 权重、50 层、
8 次评估、encoder 或两路 VAE，不注册 backend，不更改启动拒绝。

## 7. 产物与运行

| 文件 | 作用 |
| --- | --- |
| [upstream_contract.py](upstream_contract.py) | 路线图 pin 的仓库内证据 + 公开 revision pin + `verify_pinned_sources` / `verify_vendored_upstreams` |
| [v2_contract.py](v2_contract.py) | V2 契约解析、serving/request 门、**源码证明的调度**、keep 规则、VAE pin 解析、稀疏执行门 |
| [vsa_h3_replay.py](vsa_h3_replay.py) | **精确 H3 VSA 独立复现**：几何/分数/块选择/变长块 attention/gate 残差 + 独立稠密 mask 交叉验证 |
| [vsa_tiles.py](vsa_tiles.py) / [vsa_reference.py](vsa_reference.py) | 通用 flat-tile masked-softmax 参考（原图块级 oracle，非 H3 几何；H3 精确复现见 `vsa_h3_replay`） |
| [v2_launcher.py](v2_launcher.py) | 只读 metadata loader（provenance 可选）+ 计划式 launcher + fail-closed 能力门 |
| [fixtures.py](fixtures.py) / [golden_export.py](golden_export.py) | 元数据 fixture / host 对照 golden 导出 |
| [upstream_vllm_omni/](upstream_vllm_omni/) [upstream_fastvideo_kernel/](upstream_fastvideo_kernel/) | vendored 精确源 + PROVENANCE |
| [make_manifest.py](make_manifest.py) → [manifest.json](manifest.json) | 文件 SHA/字节、pin、未验证项、非声明 |
| [vsa_910a_torch_candidate.py](vsa_910a_torch_candidate.py) | 小形状诊断算子：每 head 独立稀疏 K/V、prefix/video 单独执行、全块 gate 压缩项；语义 pair 与实算 padded cells 分开 |
| [tests/](tests/) | 公开源绑定、本地 VAE、CPU 算子和逐 head 回归；本轮结果见 [CPU 回执](../../../../docs/h3-910a-fasth3-v2-cpu-dispatch.md) |

```bash
python3 -B -m unittest discover -s artifacts/deploy/variants/fastvideo/tests
python3 artifacts/deploy/variants/fastvideo/golden_export.py --out /tmp/vsa_golden.json   # flat-tile oracle
```

## 8. 剩余边界 / 下一道门

1. **小形状验证不是生产实现**：TS-134 CPU Torch 的 180 个测试全部通过，包括独立 per-head oracle 对照；无 V2 checkpoint、完整生成、性能或显存结论。
2. **kernel 数值**：BF16/FP32-accum 与双精度复现的偏差需要 host 上 bf16 仿真或实测对齐；
   平局选择与 provider 差异同样待实机确认。
3. **真实 [V2 推理配置](release_metadata/fastvideo_inference.json) 和 [模块索引](release_metadata/modular_model_index.json)** 逐 Git blob 和 SHA-256 戳验。本发布记录 `num_inference_steps=9`，但明确 `transformer_forwards=8` 和八个正时间点；vLLM-Omni 追加终点零，执行八次，不把 vendor CLI 的 9 误作 9 NFE。公开 `sm100a` 配置不代表 910A 已验证。
4. **910A 无 VSA kernel**：官方路径即稠密 SDPA（且无 gate），不能称 V2；如需 910A 加速，
   必须实现训练对应的 VSA tile/gate TIK/TBE/AscendC 算子并过本目录的 replay 数值门。
5. **依赖来源**：本项目仓库外的精确来源已给出 URL/commit/sdist sha256；未搬运任何权重。

## 9. 非声明

小形状测试不读取、下载或转换此模型的权重，不声称任何端到端时延、吞吐、显存或画质结果，也不修改现网服务与生产 FastH3。