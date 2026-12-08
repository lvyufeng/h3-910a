"""Per-card HBM budget: can the whole DiT stay resident on a 910A card?

The 4090 recipe streams forty of fifty blocks because its 24 GB cannot hold the
20.97 GB of weights plus activations. A single 910A card has 32 GB, so the same
plan may be unnecessary: if the whole DiT fits, a card can skip the 774.7 GB of
host traffic one clip otherwise implies. This module prices both options in
bytes only; it measures nothing and assumes no achieved bandwidth or efficiency.
"""
from __future__ import annotations

from fractions import Fraction

if __package__:
    from . import token_geometry as geometry, weight_layout as layout
else:
    import token_geometry as geometry
    import weight_layout as layout

GB = 10 ** 9
WEIGHTS_PAYLOAD_BYTES = layout.PAYLOAD_BYTES
TOKENS = geometry.tokens(**geometry.SEEN)['dit_tokens_excluding_text']
HIDDEN, QKV, ATTN, FFN = 5376, 21504, 7168, 28672
HEADS, HEAD_DIM = 56, 128
MODEL_DTYPE_BYTES = 2            # bf16 activations, per the audited static defaults
FP32_BYTES = 4
TEMPORARY_FACTOR = Fraction(3, 2)
HBM_CAPACITY = {'ascend910a': 32 * GB, 'rtx4090': 24 * GB}
HBM_BANDWIDTH_GBPS = {'ascend910a': 1200.0, 'rtx4090': 1008.0}
RESERVED_BYTES = 2 * GB          # runtime, kernels, allocator slack (allowance, not measured)


def _require(condition, code):
    if not condition:
        raise ValueError(code)


def activation_tensors(tokens=TOKENS, dtype_bytes=MODEL_DTYPE_BYTES):
    """Named activation buffers of one DiT forward, before temporaries."""
    _require(tokens > 0 and dtype_bytes > 0, 'bad_activation_inputs')
    return {'hidden': tokens * HIDDEN * dtype_bytes,
            'qkv': tokens * QKV * dtype_bytes,
            'attention_out': tokens * ATTN * dtype_bytes,
            'mlp_wide': tokens * FFN * dtype_bytes,
            'attention_scores': HEADS * tokens * HEAD_DIM * dtype_bytes}


def activation_bytes(tokens=TOKENS, dtype_bytes=MODEL_DTYPE_BYTES,
                     temporary_factor=TEMPORARY_FACTOR):
    """Live activation bytes with a stated temporary allowance."""
    _require(Fraction(temporary_factor) >= 1, 'temporary_factor_below_one')
    tensors = activation_tensors(tokens, dtype_bytes)
    return int(sum(tensors.values()) * Fraction(temporary_factor))


def all_resident_footprint(device='ascend910a', tokens=TOKENS,
                           dtype_bytes=MODEL_DTYPE_BYTES, reserved=RESERVED_BYTES):
    """Weights + activations + reserved allowance for an all-resident card."""
    _require(device in HBM_CAPACITY, 'unknown_device')
    return WEIGHTS_PAYLOAD_BYTES + activation_bytes(tokens, dtype_bytes) + reserved


def budget(device='ascend910a', tokens=TOKENS, dtype_bytes=MODEL_DTYPE_BYTES,
           reserved=RESERVED_BYTES):
    _require(device in HBM_CAPACITY, 'unknown_device')
    footprint = all_resident_footprint(device, tokens, dtype_bytes, reserved)
    capacity = HBM_CAPACITY[device]
    return {'device': device, 'tokens': tokens, 'dtype_bytes': dtype_bytes,
            'weights_bytes': WEIGHTS_PAYLOAD_BYTES,
            'activations_bytes': activation_bytes(tokens, dtype_bytes),
            'reserved_bytes': reserved, 'footprint_bytes': footprint,
            'capacity_bytes': capacity, 'margin_bytes': capacity - footprint,
            'fits_all_resident': footprint <= capacity,
            'fill_fraction': float(Fraction(footprint) / capacity)}


def streamed_traffic_per_clip(resident_blocks=layout.RESIDENT_BLOCKS, forwards=50):
    """Host traffic if the 4090 recipe is kept (forty blocks streamed per forward)."""
    streamed = (layout.BLOCKS - resident_blocks) * layout.BLOCK_BYTES
    return {'streamed_per_forward': streamed, 'streamed_per_clip': streamed * forwards,
            'resident_footprint': resident_blocks * layout.BLOCK_BYTES +
            (layout.PAYLOAD_BYTES - layout.BLOCKS * layout.BLOCK_BYTES)}


def stream_time_s(gbps, streamed_bytes):
    _require(gbps > 0, 'bandwidth_must_be_positive')
    return Fraction(streamed_bytes) / Fraction(gbps) / GB


def options_table(tokens=TOKENS, pcie_gbps=(8, 12, 16, 25), dtype_bytes=MODEL_DTYPE_BYTES):
    """Both recipes priced in bytes: 4090-style streaming versus all-resident."""
    streamed = streamed_traffic_per_clip()
    resident = budget('ascend910a', tokens, dtype_bytes)
    rows = []
    for rate in pcie_gbps:
        rows.append({'pcie_gbps': rate,
                     'streamed_s_per_clip': float(stream_time_s(rate, streamed['streamed_per_clip'])),
                     'all_resident_s_per_clip': 0.0})
    return {'tokens': tokens, 'streamed': streamed, 'all_resident': resident, 'rows': rows}


def hbm_budget_receipt():
    resident = budget('ascend910a')
    reference = budget('rtx4090')
    streamed = streamed_traffic_per_clip()
    return {
        'schema': 'h3.convrot.hbm_budget/v1',
        'why': 'a 910A card has 32 GB and the DiT payload is 20.97 GB, so the whole model may '
               'fit resident; the 4090 recipe streams forty blocks because 24 GB does not',
        'model': {'weights_payload_bytes': WEIGHTS_PAYLOAD_BYTES,
                  'tokens': TOKENS, 'hidden': HIDDEN, 'qkv_width': QKV,
                  'attention_width': ATTN, 'ffn_width': FFN,
                  'heads': HEADS, 'head_dim': HEAD_DIM,
                  'activation_dtype_bytes': MODEL_DTYPE_BYTES,
                  'temporary_factor': float(TEMPORARY_FACTOR),
                  'reserved_bytes': RESERVED_BYTES,
                  'source': 'audited file layout plus derived token geometry; dtype from the '
                            'audited static precision defaults'},
        'activation_tensors': activation_tensors(),
        'ascend910a_all_resident': resident,
        'rtx4090_all_resident': reference,
        'streaming_option': streamed,
        'options': options_table(),
        'unknown_inputs': ['achieved sustained host-to-device bandwidth per card',
                           'achieved INT8 throughput at the production token shape',
                           'real allocator and runtime overhead beyond the reserved allowance',
                           'text encoder and VAE residency policy (they are not in the DiT payload)'],
        'not_claimable': ['no measurement of any kind is contained here',
                          'fits is a byte comparison against the vendor capacity, not a memory test',
                          'no timing, compression or parity conclusion follows'],
    }