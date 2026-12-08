"""Host-side layout permutation for the production projection kernels.

The verified B05 packers are fixed to one shape (M=16, K=5376, N=21504). The
K-chunked production emitter needs the same physical operands at other shapes and
in K slices, so this module states the permutation generically and is checked
byte-for-byte against the validated B05 packers at their shape.

Packing is a pure layout permutation: no cast, no rotation, no arithmetic on the
values. Nothing here touches a device; the caller owns transport.
"""
from __future__ import annotations

PANEL = 64      # output columns per weight panel
C0 = 32         # K bytes per contiguous chunk
N0 = 16         # output columns per I32 tile


class PackError(ValueError):
    """Packing input that cannot be laid out, with a constant code."""


def _require(condition, code):
    if not condition:
        raise PackError(code)


def _as_bytes(data, expected, code):
    _require(isinstance(data, (bytes, bytearray, memoryview)), code)
    view = bytes(data)
    _require(len(view) == expected, code + '_length')
    return view


def activation_k1(k):
    _require(type(k) is int and k > 0 and k % C0 == 0, 'k_not_multiple_of_32')
    return k // C0


def pack_activation(data, rows, k):
    """Dense row-major signed bytes [rows, K] -> GM [K1, rows, 32] (k1-major)."""
    k1 = activation_k1(k)
    source = _as_bytes(data, rows * k, 'activation_bytes')
    out = bytearray(rows * k)
    for index in range(k1):
        plane = index * rows * C0
        for row in range(rows):
            start = row * k + index * C0
            dest = plane + row * C0
            out[dest:dest + C0] = source[start:start + C0]
    return out


def pack_weight_panel(data, k, panel=PANEL):
    """Dense [panel rows, K] weight bytes -> GM panel [K1, panel, 32]."""
    _require(type(panel) is int and panel > 0 and panel % N0 == 0, 'panel_not_16_multiple')
    k1 = activation_k1(k)
    source = _as_bytes(data, panel * k, 'weight_panel_bytes')
    out = bytearray(panel * k)
    for index in range(k1):
        plane = index * panel * C0
        for row in range(panel):
            start = row * k + index * C0
            dest = plane + row * C0
            out[dest:dest + C0] = source[start:start + C0]
    return out


def pack_weight(data, n, k):
    """Dense [N, K] weight bytes -> GM [panels, K1, 64, 32], panel-major."""
    _require(type(n) is int and n > 0 and n % PANEL == 0, 'n_not_multiple_of_64')
    source = _as_bytes(data, n * k, 'weight_bytes')
    panels = n // PANEL
    out = bytearray(n * k)
    panel_bytes = PANEL * k
    for index in range(panels):
        start = index * panel_bytes
        packed = pack_weight_panel(source[start:start + panel_bytes], k)
        out[start:start + panel_bytes] = packed
    return out


def unpack_output(data, rows, n):
    """GM [N/16, rows, 16] I32 bytes -> dense row-major [rows, N] int32 bytes."""
    _require(type(n) is int and n > 0 and n % N0 == 0, 'n_not_multiple_of_16')
    source = _as_bytes(data, rows * n * 4, 'output_bytes')
    out = bytearray(rows * n * 4)
    tiles = n // N0
    for tile in range(tiles):
        for row in range(rows):
            for lane in range(N0):
                src = ((tile * rows + row) * N0 + lane) * 4
                dest = ((row * n) + tile * N0 + lane) * 4
                out[dest:dest + 4] = source[src:src + 4]
    return out


def chunk_offsets(rows, k, k_chunk, panel=PANEL):
    """Byte ranges of each K slice inside the packed GM operands.

    Activation chunks are contiguous because the activation layout is K1-major;
    a weight chunk is contiguous inside one panel. These are exactly the offsets
    the chunked emitter slices with ``x[k1]`` / ``w[panel, k1]``.
    """
    k1 = activation_k1(k)
    _require(type(k_chunk) is int and k_chunk > 0 and k_chunk % C0 == 0, 'bad_k_chunk')
    _require(k % k_chunk == 0, 'k_chunk_does_not_divide_K')
    per_chunk = k_chunk // C0
    activation = [{'chunk': index, 'offset': index * rows * k_chunk,
                   'length': rows * k_chunk} for index in range(k // k_chunk)]
    weight = [{'chunk': index, 'offset': index * panel * k_chunk,
               'length': panel * k_chunk} for index in range(k // k_chunk)]
    _require(activation[-1]['offset'] + activation[-1]['length'] == rows * k, 'activation_coverage')
    _require(weight[-1]['offset'] + weight[-1]['length'] == panel * k, 'weight_coverage')
    _require(k1 % per_chunk == 0, 'k_chunk_not_aligned_to_k1')
    return {'activation': activation, 'weight': weight, 'k_chunks': k // k_chunk}


def packer_receipt():
    return {
        'schema': 'h3.convrot.production_packer/v1',
        'contract': {
            'activation': 'dense [rows,K] -> GM [K/32, rows, 32], k1-major, 32-byte columns',
            'weight': 'dense [N,K] -> GM [N/64, K/32, 64, 32], 64-column panels, panel-major',
            'output': 'GM [N/16, rows, 16] -> dense [rows,N] int32 row-major',
            'k_chunking': 'a K slice of the activation is contiguous inside its k1 planes; '
                          'a K slice of a weight panel is contiguous inside the panel',
        },
        'equivalence': 'byte-for-byte against the validated B05 packers at M=16/K=5376/N=21504 '
                       'is asserted by the offline tests',
        'shapes_covered': {'qkv': [5376, 21504], 'out': [7168, 5376],
                           'mlp_up': [5376, 28672], 'mlp_down': [14336, 5376]},
        'not_claimable': ['no device, transport or kernel execution is performed here',
                          'packing correctness is structural; numeric results still need the device run'],
    }