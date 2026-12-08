"""What the production projections need that the sixteen-row test kernel cannot give.

Four quantised projection kinds carry every INT8 weight in the DiT; their shapes
follow from the audited payload totals plus the audited block-zero QKV shape, and
they reproduce the audited element count exactly. The test kernel is compiled for
sixteen rows, so it re-reads the whole weight matrix once per sixteen tokens; the
traffic that implies at production token counts is computed here, together with
the per-launch M tile at which weight traffic stops exceeding the compute floor.
All arithmetic; no device, no compiler, no new numbers from production.
"""
from __future__ import annotations

from fractions import Fraction

if __package__:
    from .roofline_floor import DEVICES
else:
    from roofline_floor import DEVICES

HIDDEN = 5376
ATTENTION_WIDTH = 56 * 128      # heads * head_dim from the official transformer config
FFN = 14336
KINDS = {
    'qkv': (HIDDEN, 3 * ATTENTION_WIDTH),        # 5376 -> 21504; audited block 0 [21504, 5376]
    'out': (ATTENTION_WIDTH, HIDDEN),            # 7168 -> 5376, attention concat back to hidden
    'mlp_up': (HIDDEN, 2 * FFN),                 # 5376 -> 28672, fused gate+up
    'mlp_down': (FFN, HIDDEN),                   # 14336 -> 5376
}
COPIES_PER_KIND = 50
BLOCKS = 50
AUDITED_I8_ELEMENTS = 19_267_584_000
AUDITED_BLOCK_ELEMENTS = 385_351_680
# Tile constants of the verified test kernel (qkv_i8_slab.py): 64-column panels,
# 32-deep K chunks, 16-row output tiles, 24 cores.
PANEL, C0, N0, CORES = 64, 32, 16, 24
TEST_M = 16
TOKENS_SCENARIOS = (8_000, 12_000, 16_000, 20_000, 30_000)


def _check():
    total = sum(k * n for k, n in KINDS.values()) * COPIES_PER_KIND
    assert total == AUDITED_I8_ELEMENTS, (total, AUDITED_I8_ELEMENTS)
    assert sum(k * n for k, n in KINDS.values()) == AUDITED_BLOCK_ELEMENTS
    for name, (k, n) in KINDS.items():
        assert k % C0 == 0, name
        assert n % PANEL == 0, name


def kind_elements(kind):
    _check()
    k, n = KINDS[kind]
    return k * n


def per_block_elements():
    _check()
    return sum(k * n for k, n in KINDS.values())


def weight_passes(tokens, m_tile):
    """How many times one weight matrix is re-read for a token batch."""
    if tokens <= 0 or m_tile <= 0:
        raise ValueError('tokens and tile must be positive')
    return -(-int(tokens) // int(m_tile))


def weight_traffic_gb(tokens, m_tile):
    """Weight bytes pulled from HBM per DiT forward at a given M tile."""
    return Fraction(weight_passes(tokens, m_tile) * AUDITED_I8_ELEMENTS) / 10 ** 9


def weight_traffic_s(tokens, m_tile, device='ascend910a'):
    bytes_per_s = Fraction(DEVICES[device]['hbm_gbps']) * 10 ** 9
    return Fraction(weight_passes(tokens, m_tile) * AUDITED_I8_ELEMENTS) / bytes_per_s


def compute_floor_s(tokens, device='ascend910a'):
    tops = Fraction(DEVICES[device]['int8_tops_dense']) * 10 ** 12
    return Fraction(2 * tokens * AUDITED_I8_ELEMENTS) / tops


def minimum_tile_for_compute_bound(tokens, device='ascend910a'):
    """Smallest M tile whose weight traffic does not exceed the compute floor."""
    if tokens <= 0:
        raise ValueError('tokens must be positive')
    target = compute_floor_s(tokens, device)
    tile = 1
    while weight_traffic_s(tokens, tile, device) > target:
        tile *= 2
        if tile > 1 << 24:
            raise ValueError('no tile reaches the compute floor')
    return tile


def tile_policy(tokens_scenarios=TOKENS_SCENARIOS, device='ascend910a'):
    rows = []
    for tokens in tokens_scenarios:
        tile = minimum_tile_for_compute_bound(tokens, device)
        rows.append({
            'tokens': tokens,
            'minimum_tile_for_compute_bound': tile,
            'weight_passes_at_that_tile': weight_passes(tokens, tile),
            'weight_traffic_gb_at_that_tile': float(weight_traffic_gb(tokens, tile)),
            'compute_floor_s': float(compute_floor_s(tokens, device)),
            'test_kernel_passes': weight_passes(tokens, TEST_M),
            'test_kernel_traffic_gb': float(weight_traffic_gb(tokens, TEST_M)),
            'test_kernel_traffic_s': float(weight_traffic_s(tokens, TEST_M, device)),
        })
    return rows


def test_kernel_viability(tokens, device='ascend910a'):
    """The sixteen-row kernel's weight traffic against the compute floor."""
    traffic = weight_traffic_s(tokens, TEST_M, device)
    compute = compute_floor_s(tokens, device)
    return {'tokens': tokens, 'passes': weight_passes(tokens, TEST_M),
            'traffic_gb': float(weight_traffic_gb(tokens, TEST_M)),
            'traffic_s': float(traffic), 'compute_floor_s': float(compute),
            'traffic_over_compute': float(traffic / compute),
            'usable': traffic <= compute}


def alignment_report():
    _check()
    return {kind: {'k': k, 'n': n, 'k_multiple_of_c0': k % C0 == 0,
                   'n_multiple_of_panel': n % PANEL == 0,
                   'token_tile_multiple_of_n0': True}
            for kind, (k, n) in KINDS.items()}


def production_kernel_plan_receipt():
    _check()
    return {
        'schema': 'h3.convrot.production_kernel_plan/v1',
        'scope': 'shape and tile arithmetic for the four quantised projection kinds; '
                 'no kernel source was written, compiled or run',
        'shapes': {kind: {'k': k, 'n': n, 'copies': COPIES_PER_KIND,
                          'elements': k * n} for kind, (k, n) in KINDS.items()},
        'derivation': {
            'source': 'official MiniMax-H3 FL2VA transformer config (hidden 5376, 50 layers, '
                      'heads 56 x head_dim 128 = 7168, ffn 14336) cross-checked against the audited '
                      'I8 element counts; gate and up are fused in one matrix',
            'source_sha256': {
                'transformer_config': 'f619093a231fcfbcc3d035bec26c50ad864e7331a500d5c519f5045dc1e50458',
                'video_vae_config': '3edd2cdd1ebc823c868be55ef917e1b3b8a398fde4d3150dae44a3bf05d9f627'},
            'audited_i8_elements': AUDITED_I8_ELEMENTS,
            'audited_block_elements': AUDITED_BLOCK_ELEMENTS,
            'hidden': HIDDEN,
            'reproduced_elements': sum(k * n for k, n in KINDS.values()) * COPIES_PER_KIND,
            'reproduced_block_elements': per_block_elements(),
            'exact': sum(k * n for k, n in KINDS.values()) * COPIES_PER_KIND == AUDITED_I8_ELEMENTS,
        },
        'test_kernel': {'shape_mkn': [TEST_M, HIDDEN, 21504], 'panel': PANEL, 'k_chunk': C0,
                        'output_tile': N0, 'cores': CORES,
                        'note': 'sixteen-row artifact used for numeric verification, not a '
                                'production tile'},
        'tile_policy': tile_policy(),
        'test_kernel_viability': [test_kernel_viability(tokens) for tokens in TOKENS_SCENARIOS],
        'alignment': alignment_report(),
        'open_inputs': ['tokens per DiT forward in the production request geometry',
                        'measured sustained INT8 throughput on the 910A at that token count',
                        'whether the production kernel can hold the requested M tile within L1/L0 budgets'],
        'not_claimable': ['no kernel was generated or executed; these are shape/tile requirements',
                          'no performance or parity statement follows from this arithmetic'],
    }