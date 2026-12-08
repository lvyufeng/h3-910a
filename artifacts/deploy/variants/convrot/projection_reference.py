"""Reference pipeline: the host packers and the K-chunked kernel arithmetic, end to end.

This binds three contracts that until now were checked only in isolation: the GM
layouts the device reads (``production_packer``), the integer matmul the kernel
performs, and the epilogue that turns int32 accumulators into model values. It
runs entirely on the host with plain Python integers, so it is an oracle for the
device run rather than a substitute for it: a device result that disagrees with
this pipeline disagrees with the contract.

No numpy, no device, no compile. Integer addition is exact, so K-chunk order
cannot change the accumulators; the tests assert that rather than assume it.
"""
from __future__ import annotations

if __package__:
    from . import ck_epilogue_contract as epi
    from . import ck_projection_model as model
    from . import production_packer as packer
else:
    import ck_epilogue_contract as epi
    import ck_projection_model as model
    import production_packer as packer

C0 = 32
N0 = 16
PANEL = 64


class PipelineError(ValueError):
    """Contract violation with a constant code."""


def _require(condition, code):
    if not condition:
        raise PipelineError(code)


def signed_to_bytes(rows):
    """Signed int8 rows -> two's-complement dense bytes (row-major)."""
    out = bytearray()
    for row in rows:
        for value in row:
            _require(type(value) is int and -128 <= value <= 127, 'value_out_of_i8')
            out.append(value & 0xFF)
    return bytes(out)


def bytes_to_signed(data):
    return [value if value < 128 else value - 256 for value in data]


def _activation_chunk_rows(gm, rows, k, k_chunk, chunk):
    """What the kernel reads for one chunk: rows x k_chunk signed columns."""
    k1 = k // C0
    per_chunk = k_chunk // C0
    columns = []
    for index in range(chunk * per_chunk, (chunk + 1) * per_chunk):
        for row in range(rows):
            start = (index * rows + row) * C0
            columns.append(bytes_to_signed(gm[start:start + C0]))
    # rows x k_chunk, rebuilt from the k1-major layout
    table = [[0] * k_chunk for _ in range(rows)]
    position = 0
    for index in range(per_chunk):
        for row in range(rows):
            for lane in range(C0):
                table[row][position + lane] = columns[index * rows + row][lane]
        position += C0
    return table


def _weight_chunk_panel(gm_panel, k, k_chunk, chunk, panel=PANEL):
    k1 = k // C0
    per_chunk = k_chunk // C0
    table = [[0] * k_chunk for _ in range(panel)]
    position = 0
    for index in range(chunk * per_chunk, (chunk + 1) * per_chunk):
        for row in range(panel):
            start = (index * panel + row) * C0
            for lane in range(C0):
                table[row][position + lane] = bytes_to_signed(gm_panel[start:start + C0])[lane]
        position += C0
    return table


def int32_matmul(rows, weight_nk):
    """Exact signed I8 products summed in Python ints; no wrap can occur here."""
    out = []
    for row in rows:
        acc = []
        for column in range(len(weight_nk)):
            w_row = weight_nk[column]
            total = 0
            for a, b in zip(row, w_row):
                total += a * b
            acc.append(total)
        out.append(acc)
    return out


def simulate_gm_kernel(i8_rows, weight_nk, k_chunk, blocks=24, block=0):
    """One core's view: pack, slice by K chunk, accumulate, write its output tiles.

    Returns ``{panel: [rows x 64 int32]}`` for the panels the schedule assigns to
    this block. Every value comes from integer arithmetic over the packed GM
    layouts, so this is the arithmetic the device kernel is contracted to do.
    """
    rows = len(i8_rows)
    k = len(i8_rows[0]) if rows else 0
    n = len(weight_nk)
    _require(type(block) is int and type(blocks) is int and 0 <= block < blocks,
             'block_out_of_range')
    _require(rows > 0 and k > 0 and n > 0, 'empty_operand')
    _require(all(len(row) == k for row in i8_rows), 'activation_row_width')
    _require(all(len(row) == k for row in weight_nk), 'weight_row_width')
    _require(n % PANEL == 0 and k % k_chunk == 0, 'shape_or_chunk')
    activation_gm = packer.pack_activation(signed_to_bytes(i8_rows), rows, k)
    weight_gm = packer.pack_weight(signed_to_bytes(weight_nk), n, k)
    panels = n // PANEL
    steps = panels // blocks
    _require(steps * blocks == panels, 'panels_not_divisible_by_blocks')
    chosen = [step * blocks + block for step in range(steps)]
    output = {}
    for panel in chosen:
        panel_gm = weight_gm[panel * PANEL * k:(panel + 1) * PANEL * k]
        accumulator = [[0] * PANEL for _ in range(rows)]
        for chunk in range(k // k_chunk):
            activation = _activation_chunk_rows(activation_gm, rows, k, k_chunk, chunk)
            weight = _weight_chunk_panel(panel_gm, k, k_chunk, chunk)
            partial = int32_matmul(activation, weight)
            for row in range(rows):
                for column in range(PANEL):
                    accumulator[row][column] += partial[row][column]
        output[panel] = accumulator
    return output


def full_accumulator(i8_rows, weight_nk, k_chunk, blocks=24):
    """Merge every core's panels back into dense [rows, N] int32."""
    n = len(weight_nk)
    rows = len(i8_rows)
    merged = [[None] * n for _ in range(rows)]
    for block in range(blocks):
        output = simulate_gm_kernel(i8_rows, weight_nk, k_chunk, blocks, block)
        for panel, accumulator in output.items():
            for row in range(rows):
                for lane in range(PANEL):
                    merged[row][panel * PANEL + lane] = accumulator[row][lane]
    _require(all(value is not None for row in merged for value in row), 'output_not_covered')
    return merged


def gm_output_bytes(accumulator, blocks=24):
    """Dense int32 -> the GM [N/16, rows, 16] bytes the kernel writes."""
    rows = len(accumulator)
    n = len(accumulator[0]) if rows else 0
    _require(n % N0 == 0, 'n_not_multiple_of_16')
    out = bytearray(rows * n * 4)
    for tile in range(n // N0):
        for row in range(rows):
            for lane in range(N0):
                value = accumulator[row][tile * N0 + lane]
                position = ((tile * rows + row) * N0 + lane) * 4
                out[position:position + 4] = value.to_bytes(4, 'little', signed=True)
    return bytes(out)


def unpack_accumulator(gm_bytes, rows, n):
    dense = packer.unpack_output(gm_bytes, rows, n)
    return [[int.from_bytes(dense[(row * n + column) * 4:(row * n + column) * 4 + 4],
                            'little', signed=True) for column in range(n)]
            for row in range(rows)]


def run_pipeline(i8_rows, weight_nk, x_scales, w_scales, k_chunk, blocks=24,
                 bias=None, out_dtype='bf16'):
    """Whole contract chain: simulate the kernel, unpack, apply the epilogue."""
    accumulator = full_accumulator(i8_rows, weight_nk, k_chunk, blocks)
    rows = len(i8_rows)
    n = len(weight_nk)
    unpacked = unpack_accumulator(gm_output_bytes(accumulator, blocks), rows, n)
    _require(unpacked == accumulator, 'output_round_trip')
    output = epi.finalize_matrix(unpacked, x_scales, w_scales, bias=bias, out_dtype=out_dtype)
    return {'accumulator': accumulator, 'output': output}


def worst_accumulator_bound(k):
    return k * 127 * 127


def pipeline_receipt():
    return {
        'schema': 'h3.convrot.projection_reference/v1',
        'chain': ['dense signed i8 rows', 'pack_activation GM [K/32,rows,32]',
                  'per-core K-chunk slices', 'exact integer int32 accumulation',
                  'GM [N/16,rows,16] output bytes', 'unpack_output', 'epilogue',
                  'model values'],
        'why': 'the device kernel must reproduce this arithmetic; a disagreement is a contract '
               'defect, not a tolerance question',
        'bounds': {'worst_abs_accumulator_i32': worst_accumulator_bound(14336),
                   'int32_limit': 2 ** 31 - 1,
                   'fits_without_wrap': worst_accumulator_bound(14336) < 2 ** 31},
        'assumptions': ['integer addition is exact, so K-chunk order cannot change accumulators',
                        'packing is a pure layout permutation; values are never altered',
                        'the epilogue is the one already frozen in ck_epilogue_contract'],
        'not_claimable': ['no device execution, timing or bandwidth is involved',
                          'this oracle is exact for integer arithmetic but does not model '
                          'device UB/L0C aliasing or any hardware fault'],
    }