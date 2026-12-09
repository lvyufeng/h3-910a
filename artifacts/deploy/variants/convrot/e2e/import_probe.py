#!/usr/bin/env python3
"""E2E import probe: the diffusers MiniMax-H3 components must import on 910A.

Run with PYTHONPATH={lzma_stub_dir}:{copied_runtime}/site and CANN env sourced.
Prints versions and whether the transformer model, modular pipeline and scheduler
classes are available. No weights are read here.
"""
from __future__ import annotations

import json
import sys
import time


def main() -> int:
    started = time.time()
    import torch_npu  # noqa: F401  (installs torch.npu)
    import torch
    import lzma
    import diffusers
    report = {
        'schema': 'h3.convrot.e2e_import_probe/v1',
        'torch': torch.__version__,
        'torch_npu': torch_npu.__version__,
        'diffusers': diffusers.__version__,
        'lzma_module': getattr(lzma, '__file__', None),
        'device_count': torch.npu.device_count(),
        'device_name': torch.npu.get_device_name(0) if torch.npu.device_count() else None,
    }
    from diffusers import MiniMaxH3Transformer3DModel, MiniMaxH3Scheduler
    report['transformer_class'] = MiniMaxH3Transformer3DModel.__name__
    report['scheduler_class'] = MiniMaxH3Scheduler.__name__
    try:
        from diffusers import MiniMaxH3ModularPipeline
        report['pipeline_class'] = MiniMaxH3ModularPipeline.__name__
    except Exception as exc:  # noqa: BLE001 - report, do not fabricate
        report['pipeline_error'] = f'{type(exc).__name__}: {exc}'
    report['elapsed_s'] = round(time.time() - started, 1)
    print(json.dumps(report, sort_keys=True))
    return 0


if __name__ == '__main__':
    sys.exit(main())
