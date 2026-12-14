# C133 · 原始 C31 关键帧像素身份的复算：56 个口径组合均未命中（仅离线）

## 问题

`ts58_c55_20261210.json` 记录了 C47/C55 的预处理后像素张量：`pixel_shape [2800, 1536]`、
`pixel_dtype torch.float32`、`grid_thw [[1,28,50],[1,28,50]]`、`merge_size 2`、
`pixels_sha256 0af45f2129f3ca017e75bfc784b9bf628bedf778878bcd179c440ad1b7a7800e`，
输入是两张 C31 画布（`b9c48c56…` / `7cbd7719…`）。网格与画布尺寸完全吻合
（28×16 = 448、50×16 = 800），所以不涉及缩放；未知的是归一化路径、patch 展平顺序、
patch 遍历顺序、通道顺序与两张图的先后。

## 做法

[`c133_pixel_probe.py`](c133_pixel_probe.py)（纯标准库、不写盘、无设备/权重）用仓库自带的渐变生成公式
生成两张图的像素，然后枚举 56 个明确组合：

- 归一化：`direct_half` `(v-127.5)/127.5`、`rescale_then_norm`、`double_once`、`rescale_only`、
  `raw255`、`imagenet`
- 展平：`CTHW` / `TCHW` / `HWCT`（T=2 复制同一帧）
- patch 遍历：行主序 / 列主序
- 通道：RGB / BGR
- 图像顺序：先首帧后末帧 / 反之

每种组合按 `<f` 打包 4,300,800 个 float32 求 SHA-256。

## 结果

```
python3 -B -S artifacts/deploy/variants/convrot/e2e/c133_pixel_probe.py
variants 56 matches 0
```

实测 3 分 09 秒、最大常驻 398 MB（< 512 MiB）、退出码 0。**没有任何组合命中目标摘要。**

## 结论与撤回

- **不能**声称原始 C31 PNG 的像素等于仓库生成公式的输出。此前“子代理离线复算命中
  `0af45f21…`、差异只在编码”的说法**未获独立复现，现予撤回**；`c130_results.md` 已同步改写。
- 配对身份仍然只认**实际 worker 入口的原始字节 SHA**（`c125_reference.ingress` 的双 PNG 断言），
  不接受本地重新生成、相似图或“像素等价”的替代口径。
- 未解释的剩余可能：真实处理器在该尺寸下仍做了插值/重采样、使用了本探针未覆盖的
  `image_mean`/`image_std`，或原始 PNG 的像素内容本就与生成公式不同。任一情形都只能由
  真机入口的原始字节来判定，本轮不做推测。
