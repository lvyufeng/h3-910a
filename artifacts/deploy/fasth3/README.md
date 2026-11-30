# FastH3 PDD-8 · 910A 移植

这里的 FastH3 是从 `FastVideo/FastH3-Omni-FP8` dense 导出转换的 FP16 **PDD-8 ref2va**，不是旧 FastH3 V2 DMD 或原生 H3 加 LoRA。至少需要参考素材（推荐单图）；本部署只把图生视频暴露给 OpenDirector。

- [启动与接入](../TWO_TIER_OPENDIRECTOR.md) · [5/10 秒实测](../../../docs/video-benchmarks.md)
- [PDD 核心](pdd.py)：32 个细步、8 次 forward，每次归并 4 个已训练投影头；video/audio shift 12/3，guidance 1。
- [当前发布的源码覆盖](pdd_port.patch) · [前后 SHA-256](pdd_port_manifest.json) · [离线反量化工具](../fasth3_dequant.py)。

## 已有运行时怎么启动

用 [runtime/serve_fasth3.sh](../../../runtime/serve_fasth3.sh)。这是 B 机实际使用的单阶段 TP8 布局；不会杀进程、下载权重、开启 CPU offload 或启用实验参考缓存。`serve_fasth3_split.sh` / `fasth3_910a.yaml` 是 4+4 实验配置，**不对应首页时延**。

## 如何生成源码覆盖包

在服务器上准备一份**兼容的 910A 适配版 vLLM-Omni 源码**，不是仅安装一个同名 PyPI wheel。它必须已有：910A `TORCH_SDPA` 路由、`fa910a.py` 的 TIK 启动器接口及 VAE/参考条件支持。以下命令只生成八个校验过的 Python 文件，不触碰基础或现有服务：

```bash
python3 artifacts/deploy/fasth3/prepare_pdd_port.py \
  --base /path/to/compatible-vllm-omni-source \
  --out /path/to/new-overlay
```

在**独立的私有源码副本**中覆盖对应相对路径，再使用已配置的运行环境以 editable 方式安装。不要覆盖公共或正在运行的 checkout。脚本拒绝前置文件哈希不匹配，也不自动安装依赖。启动还需 CANN、与适配版相配的 `torch_npu`/vLLM 和可信的 910A TIK FA 包（本实现默认 ACL launcher `/tmp/libfa910a.so`，TIK Python 包通过 `H3_FA215_PKG` 加入 `PYTHONPATH`）。CANN、模型和二进制不在此仓库。两档示例均复用已准备好的服务器端 FP16 权重；转换仅在被指定的服务器上操作。

仓库补丁不发布曾用于实验的非 `ref2va` 绕行、磁盘参考缓存和调用方自定义缓存键；实测图表中标注的缓存命中数字来自已有运行服务，**不是无缓存发布版的保证**。早期手动改单文件的脚本保留作研发追溯，不在兼容源上与此覆盖包叠加使用。另见[历史环境记录](TS87_BRINGUP.md)和[调优实测](https://github.com/lvyufeng/h3-910a/issues/20#issuecomment-7250345651)。

**许可证**：补丁所涉及的 vLLM-Omni 源继续按其上游 Apache-2.0 和各文件的标注授权；模型权重按各发布者条款获取和使用。
