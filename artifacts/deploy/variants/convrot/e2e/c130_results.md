# C130 · 4090 单请求观测路径的三处准入修正（仅离线，无硬件）

C125（`c125_observer.py` SHA `7dad14fdae28e25a308d5d44729b0dfa20d0affa7278a14f2e3bcabed6c497e9`、`c125_reference.py` SHA `b1d8d69f48193e6d38c09dd2845e6665845df4680862892e91a131f0c58704bf`）**字节未改**。C130 新增
`c130_observer.py`（SHA `34854c667f9f518778d7e7fd173aa4aeed8d2f10948bafe9ac1846f25a17282f`）与
`test_c130_observer.py`（SHA `7bc0e3d5b1cf064e6d7050367ad5d6b2aef09748ac9d55bbb4a31bdf9970f702`），
复用 C125 的 `_tensor` / `_sites` / `_triple` / `_read_step`，只替换准入与更新绑定。
0 设备、0 TP 组、0 INT8、0 权重、0 执行承诺；本文件不构成任何运行许可。

## 1. 修掉的三处缺口（对照 SGLang `297e54fd105e974cdf401e5b4d20253a22c16f90`）

| 缺口 | 源码依据 | C130 的绑定 |
|---|---|---|
| 预热与分组未判 | [`gpu_worker.py:575-624`](https://github.com/sgl-project/sglang/blob/297e54fd105e974cdf401e5b4d20253a22c16f90/python/sglang/multimodal_gen/runtime/managers/gpu_worker.py#L575-L624)（SHA `30d6a6846e6bf7322310474e67acca3226fa4248013cc303704e8012ee2d89ee`）：`len(batch) > 1` 走分组；`warming_up = req.is_warmup or bool(req.extra.get("server_internal_prewarm"))`；`return_req` / `defer_finalize` 会改变产物路径 | 观测必须从 `GPUWorker.execute_forward` 进入：监视 `execute_forward` 与 `_execute_forward_common` 两个真实调用，要求 `type(batch) is list`、`len == 1`、`batch[0] is` 被观测 Req、`return_req is False`、`defer_finalize is False`、`log_reqs == [req]`，且 `extra` 中无 `server_internal_prewarm` |
| 模型同一性未判 | [`stages/denoising.py:327-343`](https://github.com/sgl-project/sglang/blob/297e54fd105e974cdf401e5b4d20253a22c16f90/python/sglang/multimodal_gen/runtime/pipelines_core/stages/model_specific_stages/minimax_h3/stages/denoising.py#L327-L343)：真模型是 `getattr(transformer, "model", transformer)`；基类 [`pipelines_core/stages/denoising.py:311-316`](https://github.com/sgl-project/sglang/blob/297e54fd105e974cdf401e5b4d20253a22c16f90/python/sglang/multimodal_gen/runtime/pipelines_core/stages/denoising.py#L311-L316)（SHA `7616ec9ce0ff19c4a63107694785aaab8a2c258e7d18ba3ef3e07de1e2f00879`）带 `transformer_2` | 要求 loop 的 `model` 与 `getattr(stage.transformer, "model", stage.transformer)` 是同一对象，且 `stage.transformer_2 is None`；基类与两个模块文件按 SHA 钉住并显式 import（不再假定 stage 的局部 import 已发生） |
| 原生更新只验了 `sigma_curr` | [`denoise_loop.py:529-560,630-649`](https://github.com/sgl-project/sglang/blob/297e54fd105e974cdf401e5b4d20253a22c16f90/python/sglang/multimodal_gen/runtime/pipelines_core/stages/model_specific_stages/minimax_h3/denoise_loop.py#L529-L649)：`video_step_t = tensor([1.0 - s], fp32)`、`video_sigma_t = 1.0 - video_step_t`、`ratios = sigmas[1:] / sigmas[:-1]`、`one_minus = 1.0 - ratios`；旧 mock 甚至允许 `state is velocity` | 每个 role 每步重算 `sigma_t` / `sigma_ratio` / `one_minus_sigma_ratio` 的 FP32 字并与实际传入张量逐字比较；要求 `state` / `velocity` / `denoised_scratch` 三者存储互不相同，且分别是 loop 帧的 `video_target` / `mv_video_t` / `video_denoised_scratch`（音频同理），并核对 `video_rows` / `audio_rows` 形状 |

## 2. 复算锚点（不是新阈值，也不是观测值）

用 C123 的两张原生 FP32 sigma 表复算 `sigma_t = f32(1 − f32(1 − σ))`：视频第 49 步
`0.19672131538391113`（`σ = 0.19672130048274994`，字不同），音频第 49 步 `0.05769228935241699`
（`σ = 0.057692307978868484`）。视频 2/50、音频 8/50 步的 `sigma_t` 与 `sigma_curr` 不同，这正是 C125
只判 `sigma_curr` 会漏掉的部分。float32 除法用双精度商再舍入；两个操作数至多 24 位有效位，精确的
float32 中点（25 位）不可达，故与 torch 的 float32 除法逐位相同，代码里仍保留中点守卫。

## 3. 测试与回归

```
python3 -B -S -m unittest artifacts.deploy.variants.convrot.e2e.test_c130_observer
```

8 项全通过：完整嵌套夹具（1 次 drain、10,000 次 CUDA 返回、50 步 × 2 role 更新标量 2,400 个十六进制字符）、
11 个新准入拒绝（分组、预热、`return_req`、`defer_finalize`、错 req、绕过 worker、第二 transformer、
模型被换、更新操作数别名、非 loop 目标、标量错）、继承自 C125 的 24 个投影/时钟/放置拒绝、到期与
冲突 profiler、标量锚点、除法守卫、缺失局部变量、绑定前显式 import。选定回归共 **179 项通过**
（含既有 171 项），C125 与 C124 的 93 项清单未触碰。

## 4. 仍然没有的东西

- **C104 的独立输入张量见证仍未采集**：`input_witnesses_captured=False` 写在回执里。要在 4090 上
  取到 `video/audio/clean_cond/anchor/refined_bf16/live_front` 的字摘要，需要另外的只读生产者挂钩，
  尚未实现。
- **末帧原始 PNG 字节仍未复原**：此前“子代理离线复算命中 C47/C55 预处理后像素 SHA
  `0af45f2129f3ca017e75bfc784b9bf628bedf778878bcd179c440ad1b7a7800e`、差异只在编码”的说法，
  已由 [C133](c133_results.md) 用 56 个明确口径组合独立复算，**均未命中，现予撤回**；不得声称原始
  PNG 像素等于仓库生成公式。`c129_frames.py` 仍是未提交的有界实验。配对身份只认实际 worker 入口的
  双 PNG 原始字节 SHA（`c125_reference.ingress`）。
- **没有任何 4090 轨迹、媒体或性能数字**：ts-58 仍 `CI_ACTIVE`、ts-133/134 SSH 超时、租约 0。
  C124 原机复核仍未执行，端到端合格片/小时与 P95 仍未验收。
