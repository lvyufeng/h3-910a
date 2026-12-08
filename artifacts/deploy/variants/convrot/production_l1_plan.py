"""L1 feasibility for a K-chunked production projection kernel.

The verified B05 kernel keeps the whole activation slab for its M rows in L1 and
loops over output panels, which only fits because M is sixteen. At production
token tiles the slab grows linearly with M, so the loop order has to change: the
K axis is cut into chunks and the matmul accumulates across them. This module
works out the L1 bytes each (M, K-chunk) choice needs, against the one budget the
project has actually proven (the 430,080 bytes of local tensors that compiled and
ran in B05), and against larger hypothetical budgets clearly marked as unproven.

Pure arithmetic. No SDK, no compile, no device, no claim that a budget exists.
"""
from __future__ import annotations

from fractions import Fraction

# Verified datapoint: B05 compiled and ran with these local tensors resident.
B05_M = 16
B05_K = 5376
B05_PANEL = 64
B05_X_L1_BYTES = 86_016        # 16 rows * 5376 columns, int8
B05_W_L1_BYTES = 344_064       # 64 panels columns * 5376, int8
B05_PROVEN_L1_BYTES = B05_X_L1_BYTES + B05_W_L1_BYTES     # 430,080

PANEL = 64
SHAPES = {'qkv': 5376, 'out': 7168, 'mlp_up': 5376, 'mlp_down': 14336}
M_TILES = (16, 64, 128, 256, 512)
K_CHUNKS = (64, 128, 192, 256, 384, 512, 768, 896, 1344, 1792, 2688)
UNPROVEN_BUDGETS = {'proven_b05': B05_PROVEN_L1_BYTES, '512k_assumption': 512 * 1024,
                    '1m_assumption': 1024 * 1024}


def _require(condition, code):
    if not condition:
        raise ValueError(code)


def l1_bytes(M, k_chunk, panel=PANEL):
    """Activation slab plus one weight panel for a K-chunked step, int8 bytes."""
    _require(M > 0 and k_chunk > 0 and panel > 0, 'non_positive')
    return int(M) * int(k_chunk) + int(panel) * int(k_chunk)


def k_iterations(K, k_chunk):
    _require(K > 0 and k_chunk > 0, 'non_positive')
    _require(K % k_chunk == 0, 'k_chunk_does_not_divide_K')
    return K // k_chunk


def feasible(M, K, k_chunk, budget=B05_PROVEN_L1_BYTES, panel=PANEL):
    return {'M': M, 'K': K, 'k_chunk': k_chunk, 'budget': budget,
            'l1_bytes': l1_bytes(M, k_chunk, panel),
            'k_iterations': k_iterations(K, k_chunk),
            'fits': l1_bytes(M, k_chunk, panel) <= budget}


def candidates_for(M, K, budget=B05_PROVEN_L1_BYTES):
    rows = [feasible(M, K, chunk, budget) for chunk in K_CHUNKS if K % chunk == 0]
    return sorted(rows, key=lambda row: row['l1_bytes'])


def budget_table():
    """Every (shape, M tile, K chunk) against the proven and hypothetical budgets."""
    rows = []
    for name, K in SHAPES.items():
        for M in M_TILES:
            entry = {'shape': name, 'M': M, 'K': K, 'per_target_budget': {}}
            for budget_name, budget in UNPROVEN_BUDGETS.items():
                fitting = [chunk for chunk in K_CHUNKS
                           if K % chunk == 0 and l1_bytes(M, chunk) <= budget]
                smallest = min(fitting) if fitting else None
                entry['per_target_budget'][budget_name] = {
                    'smallest_fitting_k_chunk': smallest,
                    'k_iterations_at_that_chunk': None if smallest is None else K // smallest,
                    'l1_bytes_at_that_chunk': (None if smallest is None
                                               else l1_bytes(M, smallest)),
                }
            rows.append(entry)
    return rows


def schedule(M, K, budget=B05_PROVEN_L1_BYTES):
    """Pick the smallest fitting K chunk (largest chunk keeps the loop shortest)."""
    rows = candidates_for(M, K, budget)
    fitting = [row for row in rows if row['fits']]
    _require(fitting, 'no_k_chunk_fits_budget')
    return max(fitting, key=lambda row: row['k_chunk'])


def l1_plan_receipt():
    plans = []
    for name, K in SHAPES.items():
        for M in (64, 128, 256, 512):
            row = schedule(M, K)
            plans.append({'shape': name, 'K': K, 'M': M, 'panel_columns': PANEL,
                          'chosen_k_chunk': row['k_chunk'],
                          'k_iterations': row['k_iterations'],
                          'l1_bytes': row['l1_bytes'],
                          'within_proven_b05_budget': row['fits'],
                          'fraction_of_proven_budget': float(
                              Fraction(row['l1_bytes']) / B05_PROVEN_L1_BYTES)})
    return {
        'schema': 'h3.convrot.k_chunk_l1_plan/v1',
        'why': 'the verified kernel holds the whole activation slab in L1 and only fits because '
               'M=16; production token tiles need a K-chunked loop with matmul accumulation',
        'verified_datapoint': {'m': B05_M, 'k': B05_K, 'panel': B05_PANEL,
                               'x_l1_bytes': B05_X_L1_BYTES, 'w_l1_bytes': B05_W_L1_BYTES,
                               'proven_l1_bytes': B05_PROVEN_L1_BYTES,
                               'source': 'B05 object compiled and ran on ts-58; local tensor bytes only'},
        'unproven_budgets': dict(UNPROVEN_BUDGETS),
        'plan_within_the_proven_budget': plans,
        'open_items': ['the real per-core L1 capacity of the 910A was never measured; 430,080 bytes is '
                       'only the largest local footprint that has actually compiled and run',
                       'the matmul must accumulate across K chunks (init_l1out=False after the first), '
                       'which changes the graph and must be re-verified numerically',
                       'L0A/L0B tiling limits for M=256 and M=512 are unknown'],
        'not_claimable': ['no kernel was generated, compiled or run for these tiles',
                          'no statement that any larger L1 budget exists',
                          'no performance claim follows from the byte arithmetic'],
    }