# C131 · 4090 侧 C104 输入张量见证（仅摘要，仅离线，无硬件）

C130 的 `observe_one_request(..., witness=True)` 在**同一次**私有请求里额外记录 C104 所需的独立输入见证。
只保留 SHA-256 摘要，不保存、不转发任何张量；本文件不构成运行许可，也不产生任何性能数字。
`c130_observer.py` SHA `77c45c29281b8b60dad2e8c0e80a8a687f8de009833a145f13580c603d3f186a`，
`test_c130_observer.py` SHA `f25179c0ac4f3b6492a91611cb36b7973532d0c22c8a52e6d797307ff467b7a8`。
C125 与 C124 的 93 项清单仍未触碰。

## 1. 采集点（对照 SGLang `297e54fd105e974cdf401e5b4d20253a22c16f90`）

| 键 | 取自 | 源码依据 | 口径 |
|---|---|---|---|
| `input_ids_sha256` / `presentation_tags_sha256` / `image_token_counts` / `text_len` | 文本阶段 `_encode_fl2va_keyframes` 的**返回**帧局部 `pos_ids` / `pos_tags` / `image_token_counts` | [text_encoding.py:318-375](https://github.com/sgl-project/sglang/blob/297e54fd105e974cdf401e5b4d20253a22c16f90/python/sglang/multimodal_gen/runtime/pipelines_core/stages/model_specific_stages/minimax_h3/stages/text_encoding.py#L318-L375)（`c1be177f…`） | int64 CPU 原始字节 |
| `clean_cond_sha256` / `clean_first_sha256` / `clean_last_sha256` / `semantic_frame_indices` / `pixel_frame_indices` / `frame_count` | `batch.extra['minimax_h3_keyframe_cond_rows']`（加噪**前**） | [visual_encoding.py:217-276](https://github.com/sgl-project/sglang/blob/297e54fd105e974cdf401e5b4d20253a22c16f90/python/sglang/multimodal_gen/runtime/pipelines_core/stages/model_specific_stages/minimax_h3/stages/visual_encoding.py#L217-L276) + [constants.py](https://github.com/sgl-project/sglang/blob/297e54fd105e974cdf401e5b4d20253a22c16f90/python/sglang/multimodal_gen/runtime/pipelines_core/stages/model_specific_stages/minimax_h3/constants.py)（`0b797820…`，键名在绑定时核对） | FP32 CPU 原始字节 |
| `video_sha256` / `audio_sha256` | loop 入口参数 `initial_video_rows[video_target_slice]` / `initial_audio_rows[audio_target_slice]` | [denoise_loop.py:493-494](https://github.com/sgl-project/sglang/blob/297e54fd105e974cdf401e5b4d20253a22c16f90/python/sglang/multimodal_gen/runtime/pipelines_core/stages/model_specific_stages/minimax_h3/denoise_loop.py#L493-L494)：入口处 cond 行仍是 0，锚点在循环内才拷入，故目标切片就是纯噪声 | FP32 CPU 原始字节 |
| `anchor_sha256` | loop 入口参数 `keyframe_cond_rows` | [denoising.py:721-726](https://github.com/sgl-project/sglang/blob/297e54fd105e974cdf401e5b4d20253a22c16f90/python/sglang/multimodal_gen/runtime/pipelines_core/stages/model_specific_stages/minimax_h3/stages/denoising.py#L721-L726) 加噪后的锚 | FP32 CPU 原始字节 |
| `refined_bf16_words_sha256` | `positive.static_kwargs['prompt_embeds']` | [denoising.py:398-423](https://github.com/sgl-project/sglang/blob/297e54fd105e974cdf401e5b4d20253a22c16f90/python/sglang/multimodal_gen/runtime/pipelines_core/stages/model_specific_stages/minimax_h3/stages/denoising.py#L398-L423) 覆盖为精炼结果 | BF16 → **有符号 int16** 字（与 910A lane `word_store` 同口径） |
| `fp32_position_sha256` / `img_pos_sha256` / `audio_pos_sha256` / `update_mask_sha256` / `target_video_pos_sha256` / `packed_tags_clamped_sha256` / `pad_rows` | `positive` 分支状态 | [denoise_loop.py:172-310](https://github.com/sgl-project/sglang/blob/297e54fd105e974cdf401e5b4d20253a22c16f90/python/sglang/multimodal_gen/runtime/pipelines_core/stages/model_specific_stages/minimax_h3/denoise_loop.py#L172-L310) | 各自 dtype 的原始字节；`target_video_pos` 由 `img_pos[video_target_start:]` 导出（该运行未开 subblock，`video_pos` 不存在） |
| `live_front_bf16_words_sha256` | 第 0 步第 0 个 block 的入口 `x[:12990]` | [minimax_h3.py:1666-1681](https://github.com/sgl-project/sglang/blob/297e54fd105e974cdf401e5b4d20253a22c16f90/python/sglang/multimodal_gen/runtime/models/dits/minimax_h3.py#L1666-L1681) | BF16 → int16 字 |

## 2. 必须知道的两处口径差

- **pad 行的 tag**：4090 侧 `block_token_tags = token_tags_host[...].clamp(min=0)`，pad 行是 0；C104 的
  `packed_tags_sha256` 用 −1。因此本回执给的是 `packed_tags_clamped_sha256` 加 `pad_rows`，
  与 910A 侧比较时须把末 `pad_rows` 行置 −1 后再比，或两侧都用 clamp 口径重算。
- **读取量**：一次请求约 150 MB 主机读取（首层输入 139.7 MB、精炼文本 7.9 MB、噪声 4.3 MB，其余很小），
  只做摘要、不落盘；这是**非计时**的正确性运行，不得当作服务时延。

## 3. 未在设备上验证的假设（全部 fail closed）

`prompt_embeds` 是否 BF16（源侧只确认输入被转成 BF16，输出 dtype 取决于 `condition_proj` 与
`token_refiner` 的权重/归一化精度，离线无法判定；被拒时错误信息会带出实际 dtype，若为 FP32 须单独
记录 FP32 原始字节口径，不得与 int16 字口径混用）、文本阶段返回帧是否确有 `pos_ids`/`pos_tags`/`image_token_counts`、
`img_position_ids` 是否为 `[1,S,3]`、分支是否保留 `static_kwargs`/`img_pos`/`update_mask`/`block_token_tags`。
任一不成立都会抛错并且**不发布回执**；真实 4090 上第一次运行若被拒，即说明该假设不成立，需要按实测改绑定，
而不是放宽判据。执行程序见 [`c132_run_procedure.md`](c132_run_procedure.md)。

## 4. 测试

```
python3 -B -S -m unittest artifacts.deploy.variants.convrot.e2e.test_c130_observer
```

11 项全通过：原有 8 项（准入、标量锚点、绑定前显式 import 等）加 3 项见证测试 —— 摘要逐项与手工字节串比对、
见证为可选（默认关闭、`input_witnesses=None`）、5 个见证拒绝（缺文本阶段、缺 keyframe extras、
精炼文本非 BF16、首层输入非 BF16、packed 行数不一致）。选定回归共 **182 项通过**。

## 5. 仍然没有

没有任何 4090 轨迹、媒体或性能数字；ts-58 仍 `CI_ACTIVE`、ts-133/134 仍 SSH 超时、租约 0；
C124 原机复核仍未执行；末帧原始 PNG 字节仍未复原，且像素等价性已由 [C133](c133_results.md)
用 56 个口径组合复算、均未命中（配对仍只认实际 worker 入口的原始字节双 SHA 断言）。
单卡 910A 与 4090 的端到端合格片/小时、P95 仍未验收。
