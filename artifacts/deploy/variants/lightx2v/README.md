# LightX2V FL2VA Turbo 变体（隔离可选档，**只读 preflight**）

两个**独立可选档**的契约实现与只读审计。它们不是原生模型修改，不改现网、不改共享安装的
`vllm-omni`/`vllm` 源码、不进入 49 次前向验收口径。

> **状态：不可启动。** 本目录不提供实际启动入口。`preflight_variant.sh` 只做只读校验并
> 以 exit 2 结束；预合并的写路径（`premerge.py --apply`）**硬禁用**。原因见 §"为什么不能启动"。
> 上一版的 `launch_variant.sh` 已删除：它委托给 legacy serve 档，而那个档默认 `DLO=1`+HSDP、
> 端口 9198，且请求里不带 `lora` 字段时**静态 PEFT 适配器根本不会激活**——调用方以为在跑
> 4/8 步，模型却按 49 步跑，这是必须避免的静默错配。

| 公开 alias | 制品 | 步数/前向 | `flow_shift` | `audio_flow_shift` | alpha / rank | 特殊分支 |
|---|---|---:|---:|---:|---|---|
| `minimax-h3-turbo-fl2va-4-v10` | `minimax_h3_fl2v_turbo_4step_v1.0_768p_bf16.safetensors` | 4 / 4 | **6** | 3 | 128 / 128 | 无 |
| `minimax-h3-turbo-fl2va-8-v12` | `minimax_h3_fl2v_turbo_8step_v1.2_768p_bf16.safetensors` | 8 / 8 | **12** | 3 | 128 / 128 | **rank-16 AdaLN 分支**（50 block + 输出层 = 51 对，每对自带 alpha） |

来源：vLLM-Omni 官方 recipe `recipes/MiniMaxAI/MiniMax-H3.md` 的 "Turbo LoRA" 表（任务族、
前向数、步数、flow shift、alpha、rank、`scale*alpha/rank`、family-wide audio shift 3.0、
"`8step_v1.2` 是唯一额外适配 timestep modulation 的制品"）；SHA-256 与 revision 取自
`docs/h3-910a-variant-roadmap.md` 锁定表（`ff0edf44…`）。

## 文件

| 文件 | 作用 |
|---|---|
| `variant_contract.py` | 唯一事实源：别名、文件名、SHA、步数/shift/alpha/rank、AdaLN 规格。源文档未公布的量记为未知（`key_prefix_known=False`）。 |
| `safetensors_header.py` | 纯 Python 只读头解析 + 流式 SHA-256 + 分块读取 + BF16 解码。不依赖 `torch`/`safetensors`，内存有界。 |
| `inspect_artifact.py` | **制品守卫**（fail-closed）：`--artifact` 校验文件，`--request-*` 校验请求参数。 |
| `premerge.py` | **只读合并审计**：布局发现、模块映射、投影分组、精度例外、schedule pin。`--apply` 硬禁用。 |
| `runtime_probe.py` | 仅服务器：读已部署 `minimax_h3.lora`，只回答"这个 runtime 有没有该制品的表项"，**不证明**采样器/schedule/适配器激活。 |
| `preflight_variant.sh` | 只读 preflight：跑守门 + 审计，列出 G1–G5 未实现的门槛，**永远 exit 2**，从不启动任何进程。 |
| `tests/` | 36 个合成单测（不需要真实权重、加速器、服务器）。 |

## 只读用法

```bash
cd artifacts/deploy/variants/lightx2v
python3 -m unittest discover -s tests           # 36 passed

# 1) 制品守门（真文件在服务器上跑；必须 exit 0 才继续）
python3 inspect_artifact.py --alias minimax-h3-turbo-fl2va-8-v12 \
  --artifact /home/…/minimax_h3_fl2v_turbo_8step_v1.2_768p_bf16.safetensors \
  --receipt /tmp/v12.receipt.json

# 2) 只读 preflight：守门 + 合并审计 + 未实现门槛清单（恒 exit 2）
bash preflight_variant.sh --alias minimax-h3-turbo-fl2va-8-v12 \
  --artifact /home/…/…v1.2_768p_bf16.safetensors \
  --model /home/…/MiniMax-H3 \
  --json /tmp/v12.preflight.json
```

请求守卫（不启动服务，只校验参数）：

```bash
python3 inspect_artifact.py --alias minimax-h3-turbo-fl2va-8-v12 \
  --request-steps 8 --request-flow-shift 12 --request-audio-flow-shift 3 \
  --request-task fl2va --request-scale 1.0
```

## 为什么不能启动（G1–G5 全部未实现）

| 门槛 | 现状 | 说明 |
|---|---|---|
| **G1** resident / 无权重 offload 档 | 未实现 | legacy 档默认 `DLO=1`+HSDP；"运行时不从 CPU 搬权重"的档需要独立 profile，不能复用 |
| **G2** 独立端口 | 未实现 | 9198 属于原生档，变体不得复用 |
| **G3** 每请求显式变体 ID | 未实现 | 请求必须点名变体；不点名的请求应被服务端拒绝，而不是回落到 base |
| **G4** 采样器 + schedule 来源已校验 | 未实现 | 步数/shift 由制品固定，但蒸馏 `base_schedule` 仍须写入 `FL2VA/model_index.json` 的 `_minimax_h3.base_schedule` + `sigma_shift_scales`，或由 runtime 的文件名表提供。**本目录不得自行推导** |
| **G5** 适配器实际生效 | 未实现 | 静态 PEFT 适配器要求每个请求带 `lora={"name":…,"path":…,"scale":1.0}`；不带则静默按未蒸馏 schedule 跑。预合并档则是镜像问题：必须有 G4 的 schedule pin |

## 为什么 `--apply` 硬禁用

写一个合并后的 checkpoint 需要三件本仓库**尚未确认**的事，任一件靠猜都会产出错误权重或错误 schedule：

1. **base 分片布局**：本仓库见过 HF 风格 `model.safetensors.index.json`，也见过直接 glob
   `*.safetensors`（`scripts/merge_distill_lora.py`）。`discover_layout` 现在同时识别
   `model.safetensors.index.json` / `diffusion_pytorch_model.safetensors.index.json` /
   bare glob 三种，并如实报告命中的是哪一种、有没有缺分片；没有一种是假设的。
2. **fused / split 投影分组**：PEFT 模块可能是 `attn.qkv_proj`、`fc1`，也可能是
   `q_proj`+`k_proj`+`v_proj`、`gate_proj`+`up_proj`。把一个映射到另一个需要 fused 权重的
   **行序**和 SwiGLU 的 **gate/up 顺序**，上游只在 runtime loader 里公布。审计在两侧风格不一致时
   **拒绝**，而不是按猜的顺序拼接。
3. **蒸馏 schedule**：LightX2V 的步数/shift 契约在 **runtime 的文件名列**里，不像 FlashGen
   原生适配器那样写进 LoRA metadata。预合并成普通 checkpoint 后没有 schedule 可采样，除非
   `FL2VA/model_index.json` pin 住 `_minimax_h3.base_schedule`；本目录不推导这些数字。

## 已验证（本地，无需权重）

`python3 -m unittest discover -s tests` → **36 passed**，覆盖：

* **契约**：两个 alias、4 步 shift 6 / 8 步 shift 12、alpha/rank、两个 SHA 互不相同、
  v1.2 的 51 对 / rank 16 / 每对 alpha，以及"源文档未公布键名"被如实记为未知；
* **守卫**：合成文件通过；错 SHA、`_comfyui_` 融合导出、重命名、孤儿 A/B、坏头、主分支 rank 不符
  全部 exit 2；v1.2 缺 AdaLN → 2、部分（17 对）→ 2、无自带 alpha → **exit 3**、
  4 步文件夹带 AdaLN → 2；输出层那对键名不含 `adaln` 时按结构证据放行并记录；
* **请求**：步数/shift/task/scale 四类错误各被拒；v1.2 用 shift 6 被拒；
* **合并审计**：三种分片布局全部识别（含 bare glob）、缺失目录不崩、前缀双向映射且不瞎猜、
  fused/split 分组识别、fused-vs-split 不一致必拒、base 非 FP16 精度例外必拒、
  源 partition 已 pin schedule 必拒、缺 partition index 必报、未映射模块必拒、
  守门未过则不进入规划；`--apply` 恒 exit 2 且不写盘；
* **运行时探针**：无模块时 exit 3 + `cannot-probe-use-premerge`，不崩溃。

## 已核对的真实权重（仅下载机，未在 NPU 加载）

8 步 v1.2 的完整文件已在用户指定的服务器通过锁定 SHA-256，
`inspect_artifact.py` 返回 0。读取实有标量确认 312 对 rank-128 使用 alpha 128，
50 个 `transformer_blocks.N.adaln_proj.linear` 加上 `norm_out.linear` 共 51 对
rank-16，每对实值 alpha 16。4 步制品尚未通过完整下载和哈希校验。

## 未完成 / 硬件门槛（不得宣称 supported）

1. **4 步真实制品未校验**：只有下载机上的未完成文件；不能用其头部代替全文件 SHA。
2. **v1.2 AdaLN 已核实键名和 alpha，尚未证实绑定后的数值**：实际 H3 运行时的 packed Q/K/V、gate/up、末层映射仍需验证。
3. **G1–G5 全部未实现**：无 no-offload profile、无独立端口、无显式变体 ID、无 schedule pin、无适配器激活保证。
4. **TP2+USP4 是否装得下未证明**：不假设 singleton/TP 都合适。
5. **质量与音画未评估**：无同 prompt 的原生 49 步对照、SSIM/PSNR、盲测或音频评估；
   LightX2V 自己 Roadmap 第一条仍是"提升 Ref2VA/FL2VA Turbo 的画质与一致性"。
6. **`runtime_probe.py` 未在真机跑过**：本机无 `vllm_omni`，只验证了无模块时的安全降级。
7. **加速收益未测**：必须与原生 49 步分开列表，不得混排。

按 `AGENTS.md`，蒸馏档默认未授权；本目录是用户已批准的**独立可选档实现（审计阶段）**，
不构成对原生口径的任何修改，也不代表验收通过。