# MiniMax-H3 / FastH3 · Ascend 双档视频生成

| 模型 | 实测机器 | 怎么选 |
| --- | --- | --- |
| **MiniMax-H3**（`minimax-h3`） | A 机 · 8×910B（无后缀），32 GiB/卡 | 原模型；纯文生视频 `t2va`，或首帧/首尾帧 `fl2va` |
| **FastH3**（`minimax-h3-fasth3`） | B 机 · 8×910A，32 GiB/卡 | PDD-8 蒸馏草稿档；先加参考图再生成 `ref2va`，不支持纯文生视频 |

两机运行 CANN 9.2.0；输出为 24 fps MP4（含原生音轨）。FastH3 不是原模型的少步开关，而是独立权重。

## 5 秒 / 10 秒推理要多久？

下表是**请求的片长**；24 fps 对齐后 5 秒为 **124 帧（5.17 s）**、10 秒为 **243 帧（10.13 s）**。耗时到服务端完成出片，不含把 MP4 下载到客户端。只列可追溯的实测，不按片长比例估算。

| 模型 / 输入 | 实际像素 | 5 秒 | 10 秒 |
| --- | ---: | ---: | ---: |
| H3 · 线上原模型（T2VA） | 864×480 | 未实测 | 未实测 |
| H3 · 线上原模型（T2VA） | 1280×736 | 未实测 | 未实测 |
| H3 · 独立 49 步 FL2VA 验证服务¹ | 1344×768 | **735.9 s** 热态 / 1078.7 s 首条 | 未实测 |
| FastH3 · 单图参考 | 256×256 | **43.5 s** 热态命中 / 268.1 s 首条 | 未实测 |
| FastH3 · 单图参考 | 832×480 | **206.2 s** 热态命中 / 376.4 s 首条 | 未实测 |
| FastH3 · 单图参考 | 1344×768 | 未实测 | 未实测 |

¹ H3 的 1344×768 数据来自单独的 FL2VA 验证配置，**不是** OpenDirector 当前原生服务的纯文测速。线上 H3 有 864×480、请求 **4 秒**的成片样例：107 帧，**672.7 s**（默认 50 步）。FastH3 两个热态数字来自旧部署的同参考条件缓存命中；本仓库发布的**无缓存**配方没有这个时延保证。[测量口径与数据出处](docs/video-benchmarks.md)。

## 怎么用

**OpenDirector**：在「模型服务」添加**自部署服务 / vLLM-Omni**，填写下表。示例假设对应网关与 OpenDirector 同机。

| 模型 ID | 视频适配方式 | Base URL |
| --- | --- | --- |
| `minimax-h3` | 原生 MiniMax-H3 (`minimax_h3`) | `http://127.0.0.1:18094/v1` |
| `minimax-h3-fasth3` | FastH3-Omni (`fasth3`) | `http://127.0.0.1:18092/v1` |

H3 可只填提示词；FastH3 先接参考图。若状态查询中断，到「生成历史 → **继续查询原任务**」，不要重发生成。

**命令行**：在能访问后端的服务器上运行。下面分别提交一条 5 秒文生和一条 10 秒图生；`--out` 可省略（仅记录耗时，不下载视频）。

```bash
# A 机：原模型，显式 49 步（OpenDirector 未传时，现用原生后端默认 50 步）
python3 scripts/video_job.py generate --tier h3 --base http://127.0.0.1:9198/v1 \
  --prompt '一只橘色小猫在草地上扑球，固定镜头' --size 864x480 --seconds 5 --out h3.mp4

# B 机：FastH3，PDD-8；准备本机已有的参考图 ref.png
python3 scripts/video_job.py generate --tier fasth3 --base http://127.0.0.1:18091/v1 \
  --prompt '参考图里的小猫在草地上扑球，固定镜头' --image ref.png \
  --size 832x480 --seconds 10 --out fasth3.mp4
```

断线后运行 `python3 scripts/video_job.py wait --base URL --job-id ID`（可加 `--out`），只查询原任务。用 H3 做首尾帧生成时按顺序传 `--image first.png --image last.png`；FastH3 的图片按上传顺序作参考，不是强制首尾帧锚点。

## 部署入口与复现

- [两档启动、网关与 OpenDirector 配置](artifacts/deploy/TWO_TIER_OPENDIRECTOR.md)：需要已有的适配版 vLLM-Omni、CANN/TIK 环境及服务器上的权重，不会下载或搬运模型。
- [FastH3 移植与源码补丁](artifacts/deploy/fasth3/README.md) · [H3 独立 FL2VA 验证服务](artifacts/deploy/SERVICE.md) · [历史实验](docs/research-history.md)
- [910A 加速档开发计划](docs/h3-910a-variant-roadmap.md)：Turbo、蒸馏和少卡吞吐候选，尚未上线。
- [GitHub 路线图 #1](https://github.com/lvyufeng/h3-910a/issues/1) · [Project #10](https://github.com/users/lvyufeng/projects/10) · [精度与资源约定](AGENTS.md)
