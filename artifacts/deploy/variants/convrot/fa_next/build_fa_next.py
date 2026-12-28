#!/usr/bin/env python3
"""Build the new fa_next TIK kernel on ts-58 into the private root.

Runs on the target with the pinned runtime environment.  It does not modify any
existing runtime file; it imports the new kernel module from the private root
and writes the compiled .o/.json into <root>/fa_cache/<key>/.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
import time
from pathlib import Path

ROOT = Path('/home/h3-convrot-i8-e2e20261210c161')
B, H, N, D = 1, 56, 12992, 128


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--br', type=int, default=128)
    ap.add_argument('--bc', type=int, default=256)
    ap.add_argument('--key', default='fa_next_br128_bc256_single')
    ap.add_argument('--variant', default='v1')
    args = ap.parse_args()

    sys.path.insert(0, str(ROOT))
    os.environ['FA_NEXT_VARIANT'] = args.variant
    import tbe.common.platform as plat
    plat.set_current_compile_soc_info('Ascend910A')
    from fa_next_kernel import FlashAttentionFwd
    from flash_attention.ops.flash_attention.tiling_strategy.strategy import TilingStrategy

    os.environ['FA_BR'] = str(args.br)
    os.environ['FA_BC'] = str(args.bc)
    nz = [B, H, D // 16, N // 16, 16, 16]

    def desc(ori):
        return {'shape': list(nz), 'ori_shape': list(ori), 'dtype': 'float16', 'format': 'NZ'}

    work = ROOT / ('build_' + args.key)
    if work.exists():
        shutil.rmtree(work)
    work.mkdir(mode=0o700)
    prev = os.getcwd()
    os.chdir(work)
    start = time.monotonic()
    try:
        instance = FlashAttentionFwd(
            q=desc([B, H, N, D]), k=desc([B, H, N, D]), v=desc([B, H, N, D]),
            attn_mask=None, dropout_mask=None, alibi_mask=None,
            tiling_stgy=TilingStrategy.from_strategy_name('sparse'),
            kernel_name=args.key, disable_debug=True)
        instance.core_num = min(instance.core_num, 32)
        instance.compute_process()
        src_o = work / 'kernel_meta' / (args.key + '.o')
        src_j = work / 'kernel_meta' / (args.key + '.json')
        if not src_o.is_file():
            raise RuntimeError('kernel build produced no object: %s' % src_o)
        dest = ROOT / 'fa_cache' / args.key
        dest.mkdir(mode=0o700, parents=True, exist_ok=True)
        shutil.copy2(src_j, dest / (args.key + '.json'))
        shutil.copy2(src_o, dest / (args.key + '.o'))
        meta = json.loads((dest / (args.key + '.json')).read_text())
        report = dict(key=args.key, object=str(dest / (args.key + '.o')),
                      variant=args.variant, br=args.br, bc=args.bc,
                      object_sha256=sha(dest / (args.key + '.o')),
                      metadata_sha256=sha(dest / (args.key + '.json')),
                      kernel_name=meta.get('kernelName'), block_dim=meta.get('blockDim'),
                      build_s=round(time.monotonic() - start, 3))
        (ROOT / ('build_%s.json' % args.key)).write_text(json.dumps(report, indent=2) + '\n')
        print('BUILD_OK ' + json.dumps(report))
    finally:
        os.chdir(prev)


if __name__ == '__main__':
    main()
