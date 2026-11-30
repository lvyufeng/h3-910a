# H3 / FastH3 双档部署与 OpenDirector

[用法与 5/10 秒测速](../../README.md) · [原始性能证据](../../docs/video-benchmarks.md)

## 前置条件

两档都需要 Ascend 服务器上的**已有权重**、与其相配的 `vllm-omni`/`torch_npu` 和 CANN 9.2.0，FastH3 另需已验证的 910A TIK FA 包与 launcher。这里只整理本项目的适配和入口，**不是从空机安装整套运行时**。未领取或已有服务使用的卡，不启动第二个实例。启动器不下载权重、不杀其他进程、不替换当前服务。

## A：MiniMax-H3 原生档

用**不含 4 步蒸馏表**的原生 FL2VA checkpoint 根目录；支持 `t2va` 和 `fl2va`，不加载 LoRA。

```bash
# 仅在需要复现现有 A 机配置时，显式选择该配置。
MODEL=/path/to/MiniMax-H3-native-fp16 \
PY=/path/to/venv/bin/vllm-omni CANN_HOME=/path/to/cann-9.2.0 \
  bash runtime/serve_h3_native.sh --existing-a-profile
```

[原生启动器](../../runtime/serve_h3_native.sh)复刻现有 A 机的 **8 卡 HSDP/USP8、encoder TP8、仅文本编码器按层 offload** 配置。它不是无 offload 的 R124/R126 完整数值验收栈；无法接受现有 offload 时不要启动该模式。不要启用 DiT offload、旧蒸馏表或 LoRA 来替代原生档。若没显式传步数，现用原生后端默认 50；[命令行客户端](../../scripts/video_job.py)默认传 49。

[独立 49 步 FL2VA 验证服务](SERVICE.md)是另一条配置，不能拿它的 768 级时延当成线上 T2VA 数据。线上 FP16 文本编码修复仍是隔离候选：有[编码器实测](H3_T2VA_CONDITIONING_20261130.md)、[DiT 首块验证](H3_T2VA_DIT_PREFIX_20261130.md)，没有据此更改线上精度。

## B：FastH3 PDD-8

```bash
FASTH3_ROOT=/path/to/provisioned-fasth3 \
MODEL=/path/to/FastH3-Omni-FP16 \
  bash runtime/serve_fasth3.sh
```

[FastH3 启动器](../../runtime/serve_fasth3.sh)默认单阶段、DiT TP8、encoder TP8、dense TIK FA、VAE tiling/slicing；无 CPU offload，不启用实验参考缓存或 4+4 分阶段配置。`PY`、`CANN_ENV` 和 TIK 包目录 `H3_FA215_PKG` 可覆盖，见[移植说明](fasth3/README.md)。此配方是 `ref2va`，使用 8 步，先给参考图；不能切成原生 H3 的纯文生模式。

## 接到 OpenDirector

两台后端默认只监听各自回环地址（A 9198 / B 18091）。如网关不在该主机上，将相应 `HOST` 设置为**已授权私网地址**，不要对公网开放无鉴权的推理端口。网关位置选在自己控制且 OpenDirector 可访问的设备上；如禁止经过客户端中转，就放在服务器上，在 OpenDirector 填它的地址，而不是把本地网关作服务器间中转。权重、缓存和原始测量产物不经过客户端。

```bash
# 用独立环境，不改系统或现有 NPU 运行时；已有依赖时可略过这三行。
python3 -m venv .venv-gateway
. .venv-gateway/bin/activate
python -m pip install fastapi httpx uvicorn

# 两个网关命令分开运行。
python3 artifacts/deploy/fasth3/od_gateway.py --mode h3 \
  --backend http://A_PRIVATE_IP:9198 --listen 127.0.0.1:18094
python3 artifacts/deploy/fasth3/od_gateway.py --mode fasth3 \
  --backend http://B_PRIVATE_IP:18091 --listen 127.0.0.1:18092
```

**同机示例**如下；使用远端网关时替换回环地址，并让网关只绑定相应受控私网地址。`--backend` 不加 `/v1`，OpenDirector 的 Base URL 要加 `/v1`。

| 模型 ID | Adapter | Base URL |
| --- | --- | --- |
| `minimax-h3` | `minimax_h3` | `http://127.0.0.1:18094/v1` |
| `minimax-h3-fasth3` | `fasth3` | `http://127.0.0.1:18092/v1` |

选择「自部署服务 / vLLM-Omni」，私网且后端无 API key 时选择无鉴权。用 `GET /v1/models` 检查后端真正就绪，`GET /v1/omni/capabilities` 仅说明支持的操作。H3 的原生请求要有 `aspect_ratio`；网关会给带 `size` 的 T2VA 表单补齐缺少的字段，无损透传提示词和素材。FastH3 不声明纯文生视频。

状态查询临时断开，可以在「生成历史 → 继续查询原任务」取回成片。发布版网关只对只读状态查询的连接错误做有限重试，不重发 POST，不吞掉服务端明确失败的任务。请求已在后台运行时不要点「重新生成」；另见[已有故障与恢复](https://github.com/lvyufeng/h3-910a/issues/20#issuecomment-7271827171)。
