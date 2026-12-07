"""Deterministic synthetic full-shape I32 reference; no model, SDK or launch.

Each saved-format synthetic W row is constant apart from 2-3 tagged elements.
The closed-form reference is base*sum(X[row]) plus the weighted exceptions,
so all 344,064 words are available without a CPU inference fallback. Dense
independently computed checks in the tests guard the formula and coordinates.
"""
from __future__ import annotations

from hashlib import sha256
import struct

if __package__:
    from . import qkv_i8_slab as slab
else:
    import qkv_i8_slab as slab

M, K, N = slab.M, slab.K, slab.N
# Only rows 0/1 against W[0] have this exact witness by construction.
WITNESS = 127 * (127 * K - 1)


def activation_mk():
    rows = [bytes([127]) * K, bytes([129]) * K]
    for m in range(2, M):
        rows.append(bytes((i * (2*m+13) + i//31 * (m+3) + i//256 + 23*m) & 255 for i in range(K)))
    return b''.join(rows)


def _recipe(n):
    if n == 0:
        return 127, ((K-1, 126),)
    # Separate, non-overlapping bands exercise both sides of the K and panel
    # boundaries. The original (unpacked) output channel n drives all tags.
    return n % 253 - 126, ((n % (K//2), -128), (K//2 + (37*n) % (K//2-1), 127), (K-1, n % 251 - 125))


def dense_weight_panel(p):
    """Return just one PANEL×K chunk in the logical on-disk [N,K] order."""
    if type(p) is not int or not 0 <= p < slab.PANELS:
        raise ValueError('invalid synthetic weight panel')
    buf = bytearray()
    for n in range(p*slab.PANEL, (p+1)*slab.PANEL):
        base, tags = _recipe(n)
        row = bytearray([base & 255]) * K
        for i, v in tags:
            row[i] = v & 255
        buf.extend(row)
    return buf


def expected_mn():
    """Complete row-major little-endian I32 oracle; uses no packing functions."""
    rows = list(struct.iter_unpack(f'<{K}b', activation_mk()))
    sums = list(map(sum, rows)); raw = bytearray(M*N*4)
    for n in range(N):
        base, tags = _recipe(n)
        for m, row in enumerate(rows):
            value = base*sums[m] + sum(row[i]*(alt-base) for i, alt in tags)
            struct.pack_into('<i', raw, (m*N+n)*4, value)
    return bytes(raw)


def compare_blocked(raw):
    """Audit a completed device readback (also usable on synthetic test data).

    Reports exact full-slab numeric facts only, never attests device execution.
    All coordinates in the result refer to the logical row-major M,N matrix.
    """
    if type(raw) is not bytes or len(raw) != M*N*4:
        raise ValueError('expected one complete blocked I32 readback as bytes')
    ref = expected_mn(); got = bytearray(len(ref)); bad = 0; maxerr = 0; first = None
    for p in range(slab.PANELS):
        begin = p*slab.C_PANEL_BYTES
        panel = slab.read_i32_panel(memoryview(raw)[begin:begin+slab.C_PANEL_BYTES])
        for m in range(M):
            off = 4*(m*N+p*slab.PANEL)
            vals = panel[m*slab.PANEL:(m+1)*slab.PANEL]
            struct.pack_into('<64i', got, off, *vals)
            want = struct.unpack_from('<64i', ref, off)
            for j,(v,w) in enumerate(zip(vals,want)):
                if v != w:
                    coord = (m,p*slab.PANEL+j)
                    if first is None or coord < first:
                        first = coord
                    bad += 1; maxerr = max(maxerr, abs(v-w))
    witness = [struct.unpack_from('<i',got,0)[0],struct.unpack_from('<i',got,4*N)[0]]
    return {'words': M*N, 'mismatching_i32_words': bad, 'max_abs_i32_difference': maxerr,
            'first_mismatch_mn': first, 'got_i32_mn_sha256': sha256(got).hexdigest(),
            'expected_i32_mn_sha256': sha256(ref).hexdigest(), 'signed_witnesses': witness,
            'signed_witness_match': witness == [WITNESS,-WITNESS], 'exact_accumulator_match': not bad}
