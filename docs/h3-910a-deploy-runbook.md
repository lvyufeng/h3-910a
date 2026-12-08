# H3 910A 单卡整片部署与 8 对 8 验收 — 设备会话 runbook

本 runbook 把 #30 的交付物串成一次可执行的设备会话。它**不授权任何资源**：每一步都需要明确授权与有效租约，缺一不可。
所有阶段都在目标机（ts-58 = `ascend58`，8×910A）上执行；devbox 只做离线校验与产物生成，**不在本地编译、不下载环境/镜像、不中继权重**。

## 0. 不可让步的边界

| 项 | 约束 |
| --- | --- |
| 权重 | 只在本机 `/home/h3-*` 私有目录与模型仓库之间流动；不向 devbox/客户端中继任何字节 |
| 原生 TP 基线 | 不动；单卡候选模式另行隔离运行，不修改现网 worker / 共享 SDK |
| 精度门 | 不引入 bf16 往返、HF32/TF32、clipping、student/LoRA、skip-step |
| 资源 | 仅用 `ts_claim` 明确取得且租约有效的卡；`ts_release` 收尾 |
| 失败处理 | 写操作回执丢失 → 先回读状态；不盲目重放（C01 已用 `attempt.json`/`launcher-started` 防重放） |
| devbox | 禁止编译、禁止下载环境/镜像、禁止下载或转发权重 |

## 1. 前置检查（Phase 0）

```bash
# 在 devbox：租约与目标可达
/home/lvyufeng/.local/share/ts-fleet-bridge/venv/bin/python - <<'EOF'
import json, pathlib
leases = json.loads(pathlib.Path('/home/lvyufeng/.local/share/ts-fleet-bridge/leases.json').read_bytes())
assert leases.get('ts-58'), 'no live lease on ts-58'
print('lease ok')
EOF
ssh ascend58 'uname -sm; python3 -c "import torch, torch_npu; print(torch.__version__, torch_npu.__version__)"'
```

必须满足：`Linux aarch64`；torch `2.10.0+cpu` / torch_npu `2.10.0.post7`；CANN `9.2.0`；8 张 910A 可见；目标机磁盘/内存余量足够（DiT 20.97 GB + 编码器 66.71 GB + 激活与 VAE）。

**门禁 G0**：租约有效 + 版本匹配 + 无其他会话的进程/目录占用。任一不满足 → 停止，记录到 #30。

## 2. 阶段清单

| 阶段 | 目的 | 产物/判据 | 状态 |
| --- | --- | --- | --- |
| P1 | 同制品真投影（C02 五站摘要，block-0 QKV） | `receipt.json`：五站摘要与审计一致 | 执行器/控制器/审计器/打包器**就绪**，等授权 |
| P2 | 生产形状持续 INT8（C03） | `sustained_tops` ≥ 146.15 TOPS（150 s 目标）或用户给定阈值 | 计划就绪；目标机 runner 待写 |
| P3 | K 分段核数值验证（C04） | 设备输出与主机参考流水线**逐位相等** | 发射器/打包器/oracle 就绪；runner 待写 |
| P4 | 单卡完整有声片（两种配方） | 端到端片时、音画质量、峰值内存 | 玩家脚本待写（依赖 P2/P3 通过） |
| P5 | 2/4/8 路并发 | 每档吞吐/延迟/失败率 | 待 P4 |
| P6 | 8 对 8 配对验收 | `paired_acceptance.py` 全门通过 | 计分器就绪，等实测数据 |

## 3. P1 — C02 五站摘要（已完全就绪）

授权标记（必须出现在 #30 评论中，且只跑一次）：

```
h3-910a:convrot:ckquant20261208c02:execute-once
```

执行（目标机，私有 root `/home/h3-convrot-i8-ckquant20261208c02`）：

```bash
cd /home/h3-convrot-i8-ckquant20261208c02
CONVROT_ADMIT_UNTIL_NS=<epoch_ns_deadline> ./run_convrot_ckquant.sh
```

- `--help` 只打印固定说明；任何额外参数都会拒绝。
- 超时 300 s + 10 s；`launcher-started`/`attempt.json` 防重放。
- **门禁 G1**：`receipt.json` 的五个 station 摘要与离线 `ck_projection_model_20261208.json` 一致；任何不一致 → 保留 `private-error.txt` 与原始日志，停止，不在原地重跑。

## 4. P2 — C03 生产形状持续 INT8

问题已被离线固定（[production_bench_plan.py](../artifacts/deploy/variants/convrot/production_bench_plan.py)）：

- 四形状 × M=256：qkv（K=5376,N=21504,B=24,KC=1344）、out（7168,5376,21,896）、mlp_up（5376,28672,16,1344）、mlp_down（14336,5376,21,896）；
- 每核权重重读 = 步数；激活重读 = 步数×K 段数；GM/局部字节固定；
- 验证切片 4 行 × 4 面板（64 列）× K，期望值由主机 oracle 给出；
- 计分 `sustained_tops = 2×M×K×N / 中位秒数`，并报 min/max 与占峰值比。

**门禁 G2**：verification 切片逐位相等；≥3 次预热 + ≥10 次测量；无 device error；报告所占峰值比。若 146.15 TOPS 不可达，按实测给出可达效率，并把结论如实写回 #30（不改成更小的形状掩盖）。

## 5. P3 — K 分段核数值验证（C04）

- 设备侧：用 [production_i8_chunked.py](../artifacts/deploy/variants/convrot/production_i8_chunked.py) 构建 M=256 的 out 投影（最小 K 形状）与一个 qkv 片段；
- 主机侧：用 [projection_reference.py](../artifacts/deploy/variants/convrot/projection_reference.py) 生成期望 int32/输出；
- **门禁 G3**：设备输出与 oracle **完全相等**（整数算术无容差）。不一致即契约缺陷，不得以「接近」通过。

## 6. P4 — 单卡完整有声片

两种候选配方，同输入/种子/片长/步表/NFE：

1. **A：4090 配方** — DiT 常驻 10 层 + 40 层流式（15.49 GB/forward），编码器/VAE offload；
2. **B：全常驻** — 整张 DiT 常驻（25.36 GB footprint，余量 6.64 GB），编码器逐层流式（66.71 GB/请求）。

记录：片时、有效 NFE、文本编码/DiT/VAE 各阶段耗时、峰值 HBM、host 流量、音画质量（与 4090 同输入对比）、失败/OOM。

**门禁 G4**：能产出完整有声片（音轨非静音、画面无黑帧/坏帧）；两种配方各至少 3 片；质量不降。

## 7. P5/P6 — 并发与 8 对 8 配对

- P5：同一后端起 2/4/8 个独立 worker（每卡 1 路），预热后测吞吐与 P50/P95；
- P6：8 卡 8 路 vs ts-133 8 卡 8 路，同批输入/种子；用 [paired_acceptance.py](../artifacts/deploy/variants/convrot/paired_acceptance.py) 判定：

| 硬门 | 要求 |
| --- | --- |
| 同输入/种子/音画/步表/NFE/媒体/缓存/负载 | 全部一致，否则判据无效 |
| 8 路真实并发、8 张不同物理卡 | 每路 `device_id` 不同 |
| 合格有声片 | 每侧 ≥40 片 |
| 合格片/小时比值 | ≥ 1.00 |
| 提交→完整片 P95 | ≤ 1.00 倍 4090 |
| 质量 | 不降（同判据） |
| 失败/OOM | 不更差 |

**门禁 G5**：以上全部通过才可称「持平」；任何一项不满足如实报告，不挑选有利指标。

## 8. 证据与收尾

- 每个阶段把 receipt/日志提交到 repo（`artifacts/deploy/variants/convrot/…`），在 #30 评论附 commit 与 SHA-256；
- 结束前：停掉实验进程、清理私有 IPC/临时目录、`ts_release` 租约、确认无残留 kernel 进程；
- 更新 #30/#25/#21 与 Project #10 字段（状态、下一阶段、阻塞条件）。

## 9. 异常与回滚

| 现象 | 处理 |
| --- | --- |
| 回执丢失/超时 | 先回读 `receipt.json`/`attempt.json`/租约状态，确认未执行再决定；禁止盲目重放 |
| 内核构建失败 | 保存 CCE 错误日志，停止该阶段，不修改共享 SDK |
| 数值不一致 | 保留设备输出与 oracle 摘要，判契约缺陷，回退到离线复算 |
| OOM/设备错误 | 记录峰值内存与错误码，回退到更保守的配方（B→A 或减小 M tile），不掩盖 |
| 其他用户进程/数据 | 不触碰、不删除；报告并让出 |