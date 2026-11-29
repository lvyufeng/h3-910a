# FastH3 PDD-8 移植补丁（B 机 / ts-87，Ascend910A）

FastH3 = MiniMax-H3 同架构的 **PDD-8 蒸馏学生**。权重是完整 dense 导出
（`FastVideo/FastH3-Omni-FP8`，已离线反量化为 FP16），不需要 LoRA 融合。

本目录是把 PDD 采样接入 `vllm_omni` 原生 H3 栈的最小补丁：

| 文件 | 作用 |
|---|---|
| `pdd.py` | PDD 数学核心：细网格、shift（video 12 / audio 3）、每步积分权重、块融合权重 |
| `patch_model.py` | 给 native transformer 加 `pdd_steps` 架构字段与 `MiniMaxH3PDDHead`（32 头加宽 final projection，按步输出块融合结果）+ `prepare_pdd()` |
| `patch_denoise_loop.py` | 去噪循环加 PDD 路径：用计划的 node sigmas 替换调度器 sigma，逐步传 `pdd_step`，状态更新 `x += (σ_next − σ_curr)·v` |
| `patch_pipeline.py` | 管线在 `arch.pdd_steps > 0` 时建 PDD 计划、把计划传进循环（request 模式；step 模式暂不支持） |

## 契约（来自 FastVideo 源码 `fastvideo/layers/pdd.py`）

- 细网格 `u = linspace(0.999, 0, 33)` float64，`pdd_steps=32`，8 个运行时步取 `[0,4,…,32]`
- 模态 shift `f_s(u) = s·u·M/(u·(s−1)+M)`，`M=0.999`；video s=12、audio s=3
- 每段权重 `Δσ_j = f_s(u_{j+1}) − f_s(u_j)`；块内归一化后与 4 个头做加权平均
- 状态推进 `x += (σ_next − σ_curr)·v`，`v = eps − x0`（native H3 的 raw 方向）
- 模型时间输入 `t = 1 − σ`；guidance 1.0

## 已做的验证（CPU）

- 网格/节点 sigma：video `0.999, 0.987247, …, 0.630947, 0`；audio `0.999, …, 0.2997, 0`
- 融合权重与逐头加权平均：最大误差 ~5e-7（fp32）
- 更新恒等式 `x + ΣΔσ_j·v_j == x + block_total·(fused·h)`：误差 ~1e-7
- `MiniMaxH3PDDHead` 与手工 4 头加权：误差 ~3e-4（fp32 大矩阵累积，相对 ~4e-6）

## 应用方式

```bash
python artifacts/deploy/fasth3/patch_model.py        <vllm_omni>/.../minimax_h3_transformer.py
python artifacts/deploy/fasth3/patch_denoise_loop.py <vllm_omni>/.../denoise_loop.py
python artifacts/deploy/fasth3/patch_pipeline.py     <vllm_omni>/.../pipeline_minimax_h3.py
```

补丁均带幂等检查（重复应用会拒绝），并保留 `.pre_pdd` 备份。

## OpenDirector 接入（浏览器模式 / 本机）

OpenDirector 装在 Mac 的 `/Applications/OpenDirector.app`（Electron 0.1.6 + 自带
Python 3.12 运行时，workspace 在 `~/Library/Application Support/OpenDirector/workspace`）。
在这台 macOS 27.0.1 上 Electron 壳启动即退出（bundle 签名损坏、重签后仍被
`codesign_util`/系统拒绝），因此改用**同一个 App 自带运行时**以浏览器模式启动：

```sh
PY=/Applications/OpenDirector.app/Contents/Resources/runtime/python/cpython-3.12.16-macos-aarch64-none/bin/python3
OPENDIRECTOR_ROOT="$HOME/Library/Application Support/OpenDirector/workspace" \
  "$PY" -m opendirector_api.server --port 8000
# 浏览器打开 http://127.0.0.1:8000
```

FastH3 服务在 ts-87（8×910A）上监听 `0.0.0.0:18091`，Mac 经 tailnet 直连
`http://100.98.76.27:18091/v1`（远端 sshd `AllowTcpForwarding no`，SSH 隧道不可用）。

原生 `vllm-omni serve` 不实现 `GET /v1/omni/capabilities`，OpenDirector 的可用性
检测会显示 `protocol_unavailable`。`od_gateway.py` 在 Mac 上补这份发现文档并把
其余请求原样反代到 FastH3：

```sh
"$PY" artifacts/deploy/fasth3/od_gateway.py \
  --backend http://100.98.76.27:18091 --listen 127.0.0.1:18092 --model minimax-h3-fasth3
```

OpenDirector 模型连接（已写入 workspace）：

| 字段 | 值 |
|---|---|
| modelId | `minimax-h3-fasth3` |
| connectionType / protocol | `self_hosted` / `vllm_omni` |
| videoAdapter | `fasth3` |
| url | `http://127.0.0.1:18092/v1` |
| authMode | `none` |

验证：可用性检测 `image_to_video -> available (supported)`；经网关提交一次 256p
ref2va，服务端 `status: completed`，网关下载到 1,395,958 B 的 MP4，耗时 266.6 s
（冷态，含 vision/VAE kernel 编译）。
