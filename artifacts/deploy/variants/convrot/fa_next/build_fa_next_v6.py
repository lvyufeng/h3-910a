#!/usr/bin/env python3
"""Build the fa_next v6 (K/V double-buffer prefetch) TIK kernel on ts-58.

This script is a new file; it does not modify the pinned v4 source
``fa_next_kernel.py``, its build script or its pinned object.  It imports
``fa_next_v6_kernel`` from this directory (or --source-dir), compiles it with
the same TIK recipe as ``build_fa_next.py`` and writes the object under a new
key (default ``fa_next_v6_br128_bc256``).

Run on ts-58 with the pinned runtime environment, e.g.:

  source /usr/local/Ascend/cann-9.2.0/set_env.sh
  rt=/home/h3-variants-437-copied-runtime
  export PYTHONPATH="$rt/omni:$rt/site:/usr/local/Ascend/cann-9.2.0/python/site-packages:$rt/compiler:$rt/fa"
  /home/h3-variants-21-cpython-20261130/venv/bin/python build_fa_next_v6.py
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
PINS = {
    # key: (object sha256) -- never overwritten by this script.
    'fa_next_br128_bc256': '89fe2b6bebfe3b25ab3f890d846da3748d2d4d7a5a2a14b9b1f3a0cdf501e8d7',
    'fa_next_br128_bc256_single': None,
}
B, H, N, D = 1, 56, 12992, 128


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def main() -> int:
    here = Path(__file__).resolve().parent
    ap = argparse.ArgumentParser()
    ap.add_argument('--br', type=int, default=128)
    ap.add_argument('--bc', type=int, default=256)
    ap.add_argument('--key', default='fa_next_v6_br128_bc256')
    ap.add_argument('--root', default=str(ROOT))
    ap.add_argument('--source-dir', default=str(here))
    ap.add_argument('--source-module', default='fa_next_v6_kernel')
    ap.add_argument('--no-cce', action='store_true',
                    help='do not copy the generated .cce next to the object')
    args = ap.parse_args()

    key = args.key
    if key in PINS:
        raise SystemExit('refusing to overwrite pinned object key: %s' % key)
    if not key.startswith('fa_next_v6'):
        raise SystemExit('v6 key must start with fa_next_v6 (got %r)' % key)
    if '/' in key or '..' in key:
        raise SystemExit('bad key: %r' % key)

    root = Path(args.root).resolve()
    src_dir = Path(args.source_dir).resolve()
    source_file = src_dir / (args.source_module + '.py')
    if not source_file.is_file():
        raise SystemExit('missing v6 source: %s' % source_file)

    # Snapshot the pinned v4 object before doing anything; verify after build.
    pinned_before = {}
    for pkey, psha in PINS.items():
        p = root / 'fa_cache' / pkey / (pkey + '.o')
        if p.is_file():
            pinned_before[pkey] = sha(p)
            if psha is not None and pinned_before[pkey] != psha:
                raise SystemExit('pinned v4 object changed before build: %s' % p)

    sys.path.insert(0, str(src_dir))
    os.environ['FA_BR'] = str(args.br)
    os.environ['FA_BC'] = str(args.bc)
    os.environ.setdefault('FA_NEXT_VARIANT', 'v4')

    import tbe.common.platform as plat
    plat.set_current_compile_soc_info('Ascend910A')
    from fa_next_v6_kernel import FlashAttentionFwd
    from flash_attention.ops.flash_attention.tiling_strategy.strategy import TilingStrategy

    nz = [B, H, D // 16, N // 16, 16, 16]

    def desc(ori):
        return {'shape': list(nz), 'ori_shape': list(ori),
                'dtype': 'float16', 'format': 'NZ'}

    work = root / ('build_' + key)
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
            kernel_name=key, disable_debug=True)
        instance.core_num = min(instance.core_num, 32)
        instance.compute_process()
        src_o = work / 'kernel_meta' / (key + '.o')
        src_j = work / 'kernel_meta' / (key + '.json')
        src_c = work / 'kernel_meta' / (key + '.cce')
        if not src_o.is_file():
            raise RuntimeError('kernel build produced no object: %s' % src_o)
        dest = root / 'fa_cache' / key
        dest.mkdir(mode=0o700, parents=True, exist_ok=True)
        shutil.copy2(src_j, dest / (key + '.json'))
        shutil.copy2(src_o, dest / (key + '.o'))
        if src_c.is_file() and not args.no_cce:
            shutil.copy2(src_c, dest / (key + '.cce'))
        meta = json.loads((dest / (key + '.json')).read_text())
        for pkey, psha in PINS.items():
            p = root / 'fa_cache' / pkey / (pkey + '.o')
            if pkey in pinned_before and sha(p) != pinned_before[pkey]:
                raise RuntimeError('pinned v4 object changed during build: %s' % p)
        report = dict(
            key=key,
            object=str(dest / (key + '.o')),
            metadata=str(dest / (key + '.json')),
            cce=(str(dest / (key + '.cce')) if (dest / (key + '.cce')).is_file() else None),
            variant='v6_kv_prefetch',
            source=str(source_file),
            source_sha256=sha(source_file),
            br=args.br, bc=args.bc,
            object_sha256=sha(dest / (key + '.o')),
            metadata_sha256=sha(dest / (key + '.json')),
            kernel_name=meta.get('kernelName'),
            block_dim=meta.get('blockDim'),
            build_s=round(time.monotonic() - start, 3),
            pinned_v4_before=pinned_before,
        )
        (root / ('build_%s.json' % key)).write_text(json.dumps(report, indent=2) + '\n')
        print('BUILD_OK ' + json.dumps(report))
    finally:
        os.chdir(prev)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
