"""Device-session plan for a production-shape INT8 benchmark, computed offline.

The benchmark itself has to run on the target, but everything that decides its
shape, memory, verification slice and pass conditions can be fixed here: the
kernel geometry and K chunk (from the emitters and the L1 plan), the GM buffer
sizes and host packing volume, the exact integer operation count, and a bounded
verification slice whose expected values come from the host reference pipeline.
A runner that follows this plan cannot silently benchmark a different problem.
"""
from __future__ import annotations

if __package__:
    from . import production_i8_core as core
    from . import production_i8_chunked as chunked
    from . import production_l1_plan as l1plan
    from . import production_packer as packer
else:
    import production_i8_core as core
    import production_i8_chunked as chunked
    import production_l1_plan as l1plan
    import production_packer as packer

SHAPES = {'qkv': (5376, 21504, 24), 'out': (7168, 5376, 21),
          'mlp_up': (5376, 28672, 16), 'mlp_down': (14336, 5376, 21)}
VERIFY_ROWS = 4          # rows kept in the bounded verification slice
VERIFY_PANELS = 4        # 64-column panels kept in the bounded verification slice
DEFAULT_WARMUP = 3
DEFAULT_MEASURE = 10
TOP_SHAPE = {'ascend910a': 512_000_000_000_000, 'rtx4090': 660_600_000_000_000}


class PlanError(ValueError):
    """Infeasible or inconsistent benchmark plan, with a constant code."""


def _require(condition, code):
    if not condition:
        raise PlanError(code)


def plan(shape, m, k_chunk=None, warmup=DEFAULT_WARMUP, measure=DEFAULT_MEASURE,
         card='ascend910a'):
    """Everything the on-target runner needs, with every number already checked."""
    _require(shape in SHAPES, 'unknown_shape')
    _require(card in TOP_SHAPE, 'unknown_card')
    _require(type(m) is int and m > 0 and m % 4 == 0, 'bad_m')
    _require(type(warmup) is int and warmup >= 0, 'bad_warmup')
    _require(type(measure) is int and measure >= 1, 'bad_measure')
    k, n, blocks = SHAPES[shape]
    if k_chunk is None:
        k_chunk = l1plan.schedule(m, k)['k_chunk']
    _require(k % k_chunk == 0 and k_chunk % 32 == 0, 'bad_k_chunk')
    geometry = core.derive(m, k, n, blocks)
    described = chunked.describe_chunked(m, k, n, blocks, k_chunk)
    _require(described['within_proven_budget'], 'chunk_exceeds_proven_l1')
    chunks = k // k_chunk
    verification = {'rows': list(range(VERIFY_ROWS)),
                    'panels': list(range(VERIFY_PANELS)),
                    'columns': list(range(VERIFY_PANELS * core.PANEL)),
                    'integer_products': VERIFY_ROWS * VERIFY_PANELS * core.PANEL * k}
    _require(VERIFY_ROWS <= m, 'verify_rows_exceed_m')
    _require(VERIFY_PANELS <= geometry['PANELS'], 'verify_panels_exceed_shape')
    plan_data = {
        'schema': 'h3.convrot.production_bench_plan/v1',
        'shape': shape, 'card': card,
        'geometry': {'m': m, 'k': k, 'n': n, 'blocks': blocks,
                     'panels': geometry['PANELS'], 'steps': geometry['STEPS'],
                     'k_chunk': k_chunk, 'k_chunks': chunks,
                     'k_per_matmul': k_chunk,
                     'kernel_name': described['kernel_name'],
                     'output_i32_words': geometry['output_i32_words'],
                     'worst_abs_accumulator_i32': k * 127 * 127},
        'gm_bytes': {'x': geometry['x_bytes'], 'w': geometry['w_bytes'],
                     'aux0': core.AUX_BYTES, 'aux1': core.AUX_BYTES,
                     'y': geometry['y_bytes']},
        'local_bytes': {'l1_activation': described['l1_activation_bytes'],
                        'l1_weight': described['l1_weight_bytes'],
                        'l1_total': described['l1_total_bytes'],
                        'proven_budget': described['l1_budget_bytes'],
                        'l0c_output_panel': geometry['output_panel_bytes'],
                        'ub_output_panel': geometry['output_panel_bytes']},
        'work': {'integer_multiply_adds_per_launch': m * k * n,
                 'integer_multiply_adds_per_measure': m * k * n * measure,
                 'weight_reads_per_core': geometry['STEPS'],
                 'activation_reads_per_core': geometry['STEPS'] * chunks,
                 'host_pack_bytes': {'activation': m * k, 'weights': n * k,
                                     'output': m * n * 4}},
        'verification': dict(verification,
                             oracle='projection_reference.run_pipeline on the slice',
                             rule='device slice must equal the host reference exactly; '
                                  'a mismatch is a contract defect, not a tolerance'),
        'measurement': {'warmup_launches': warmup, 'measured_launches': measure,
                        'statistic': 'median of per-launch wall time, reported with min and max',
                        'sustained_tops_formula': '2 * integer_multiply_adds / median_seconds',
                        'shape_peak_fraction_formula': 'sustained_tops / card dense INT8 peak'},
        'pass_conditions': ['verification slice equals the host reference exactly',
                            'every measured launch completes without a device error',
                            'GM bytes and local bytes match this plan exactly',
                            'sustained TOPS reported with the card peak fraction'],
        'abort_conditions': ['a kernel build or registration error',
                             'any launch error or timeout',
                             'a verification mismatch',
                             'observed GM/local bytes differ from this plan'],
        'not_compiled': True, 'device_validated': False, 'performance_measured': False,
    }
    return plan_data


def tops_from_median(integer_multiply_adds, seconds):
    _require(seconds > 0, 'non_positive_time')
    return 2 * integer_multiply_adds / seconds


def peak_fraction(tops, card='ascend910a'):
    _require(card in TOP_SHAPE, 'unknown_card')
    return tops / TOP_SHAPE[card]


def plan_receipt():
    plans = []
    for shape in SHAPES:
        plans.append(plan(shape, 256))
    return {
        'schema': 'h3.convrot.production_bench_plans/v1',
        'why': 'fix the benchmark problem offline so an on-target run cannot drift into a '
               'smaller or different measurement',
        'plans': plans,
        'cards': dict(TOP_SHAPE),
        'not_claimable': ['no kernel was built or measured',
                          'the pass conditions describe the run, not its result'],
    }