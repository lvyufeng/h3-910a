"""Orchestration for the production-shape INT8 benchmark: all logic except device binding.

The device-specific half of a benchmark is small and mechanical (build, upload,
launch, read back); the part that decides whether a run *counts* is not. This
module owns the second part: deterministic operands, a bounded verification
slice whose expected values come from the host integer oracle, warmup/measure
sequencing, statistics, and a fail-closed receipt. It is driven through a
``Backend`` interface, so the whole orchestration runs offline against a fake
backend and the same code runs on the target behind an ``AscendBackend`` that
still has to be written and validated there.

Nothing here compiles, allocates device memory or launches anything by itself.
"""
from __future__ import annotations

import json
import statistics

if __package__:
    from . import production_bench_plan as bench
    from . import projection_reference as reference
else:
    import production_bench_plan as bench
    import projection_reference as reference

SEED = 20261208


class BenchError(ValueError):
    """Benchmark orchestration violation, with a constant code."""


class Backend:
    """Device binding contract. ``AscendBackend`` is written on the target."""

    def prepare(self, plan):
        raise NotImplementedError('target backend not implemented here')

    def launch(self):
        """Run one launch and return elapsed seconds; must synchronise first."""
        raise NotImplementedError('target backend not implemented here')

    def readback_slice(self, plan, rows, columns):
        """Return int32 values as a nested list [row][column] for the slice."""
        raise NotImplementedError('target backend not implemented here')

    def close(self):
        pass


def _require(condition, code):
    if not condition:
        raise BenchError(code)


def synthetic_activation(rows, k, seed=SEED):
    """Deterministic signed int8 rows in [-63, 63]; cheap because a slice is audited."""
    state = seed & 0xFFFFFFFF
    out = []
    for _ in range(rows):
        row = []
        for _ in range(k):
            state = (1103515245 * state + 12345) & 0x7FFFFFFF
            row.append((state % 127) - 63)
        out.append(row)
    return out


def synthetic_weight_row(column, k, period=251):
    """Deterministic weight row in [-63, 63]; the contract every backend must share."""
    _require(type(column) is int and column >= 0 and k > 0, 'bad_weight_row_request')
    offset = (column * period) % 127
    return [((offset + index) % 127) - 63 for index in range(k)]


def oracle_slice(activation, rows, columns):
    """Expected int32 values for the bounded slice, from the shared operand contract."""
    _require(rows and columns, 'empty_slice')
    _require(max(rows) < len(activation), 'row_out_of_range')
    k = len(activation[0])
    weight = {column: synthetic_weight_row(column, k) for column in columns}
    return [[sum(a * b for a, b in zip(activation[row], weight[column]))
             for column in columns] for row in rows]


def statistics_of(times):
    _require(times, 'no_measurements')
    _require(all(value > 0 for value in times), 'non_positive_time')
    ordered = sorted(times)
    return {'median_s': statistics.median(ordered), 'min_s': ordered[0],
            'max_s': ordered[-1], 'count': len(ordered)}


def run_benchmark(plan, backend, seed=SEED):
    """Warm up, measure, verify the slice, then decide pass or abort — fail closed."""
    _require(isinstance(plan, dict) and plan.get('schema') ==
             'h3.convrot.production_bench_plan/v1', 'not_a_plan')
    rows = plan['verification']['rows']
    columns = plan['verification']['columns']
    m, k = plan['geometry']['m'], plan['geometry']['k']
    n = plan['geometry']['n']
    activation = synthetic_activation(m, k, seed)
    expected = oracle_slice(activation, rows, columns)
    receipt = {'schema': 'h3.convrot.production_bench_receipt/v1',
               'plan': {'shape': plan['shape'], 'm': m, 'k': k, 'n': n,
                        'k_chunk': plan['geometry']['k_chunk'],
                        'kernel_name': plan['geometry']['kernel_name']},
               'status': 'started',
               'verification': {'rows': rows, 'columns': len(columns),
                                'rule': plan['verification']['rule']},
               'timing': {}, 'tops': {}, 'abort_reason': None}
    backend_failure = None
    try:
        backend.prepare(plan)
        for _ in range(plan['measurement']['warmup_launches']):
            backend.launch()
        times = [backend.launch() for _ in range(plan['measurement']['measured_launches'])]
        statistics = statistics_of(times)
        tops = bench.tops_from_median(plan['work']['integer_multiply_adds_per_launch'],
                                      statistics['median_s'])
        observed = [[int(value) for value in row]
                    for row in backend.readback_slice(plan, rows, columns)]
        receipt['timing'] = statistics
        receipt['tops'] = {'sustained_tops': tops,
                           'median_s': statistics['median_s'],
                           'fraction_of_card_peak': bench.peak_fraction(tops, plan['card'])}
        if observed != expected:
            mismatched = sum(1 for first, second in zip(observed, expected)
                             for a, b in zip(first, second) if int(a) != int(b))
            receipt['verification'].update(evaluated=len(rows) * len(columns),
                                           mismatched=mismatched, exact=False)
            receipt['status'] = 'verification_mismatch'
            receipt['abort_reason'] = 'verification_mismatch'
        else:
            receipt['verification'].update(evaluated=len(rows) * len(columns),
                                           mismatched=0, exact=True)
            receipt['status'] = 'passed'
    except Exception as error:                     # target failures must fail closed
        backend_failure = f'{type(error).__name__}: {error}'
        receipt['status'] = 'aborted'
        receipt['abort_reason'] = 'backend_error'
        receipt['backend_error'] = backend_failure
    finally:
        try:
            backend.close()
        except Exception as error:                 # noqa: BLE001 - close must not mask the result
            receipt.setdefault('close_error', f'{type(error).__name__}: {error}')
    if receipt['status'] == 'passed':
        receipt['pass_conditions'] = {name: True for name in plan['pass_conditions']}
    receipt['not_claimable'] = ['a passed receipt is one shape and one tile, not a projection or '
                                'model result', 'no quality, latency or parity conclusion follows']
    return receipt


def receipt_is_success(receipt):
    return receipt.get('status') == 'passed' and receipt.get('verification', {}).get('exact') is True


def dump(receipt):
    return json.dumps(receipt, indent=2, sort_keys=True, allow_nan=False) + '\n'