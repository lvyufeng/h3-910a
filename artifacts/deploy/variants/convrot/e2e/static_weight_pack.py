"""Byte-only host preparation for an immutable ConvRot W8A8 weight.

Return the same ABI as production_packer.pack_weight without a Python loop per
32 bytes. No requantization, casts, device or disk I/O, no persistent copies.
Call once when populating a host layer slot, not once per token tile/forward.
"""

def pack_static_weight(source, n, k, destination=None):
    import numpy as np
    if type(n) is not int or type(k) is not int or min(n, k) <= 0 or n % 64 or k % 32:
        raise ValueError('expected complete 64-column, 32-feature panels')
    view = memoryview(source)
    if view.ndim != 1 or not view.c_contiguous or view.format not in ('b', 'B') or len(view) != n * k:
        raise ValueError('expected contiguous saved weight bytes')
    if destination is None:
        destination = bytearray(n * k)
    dst = memoryview(destination)
    if dst.ndim != 1 or not dst.c_contiguous or dst.readonly or dst.format not in ('b', 'B') or len(dst) != n * k:
        raise ValueError('destination must be exactly one writable weight slot')
    src = np.frombuffer(view, dtype=np.uint8).reshape(n//64, 64, k//32, 32)
    out = np.frombuffer(dst, dtype=np.uint8).reshape(n//64, k//32, 64, 32)
    if np.shares_memory(src, out):
        raise ValueError('distinct source and destination required')
    np.copyto(out, src.transpose(0, 2, 1, 3), casting='no')
    return destination
