"""Offline, source-only tests for the parameterised production INT8 emitter.

No TIK import, no CANN, no compiler, no device, no network and no model weights:
a graph recorder stands in for TIK exactly as in the fixed-shape B05 suite, and
every expected number is integer arithmetic derived from the official FL2VA
configuration plus the audited INT8 payload total. Importing this suite needs
only the Python standard library; running it compiles and launches nothing.
"""
from contextlib import contextmanager
import ast
import json
from pathlib import Path
import sys
import unittest

if __package__:
    from . import production_i8_core as core
    from . import qkv_i8_slab as fixed_slab
else:
    import production_i8_core as core
    import qkv_i8_slab as fixed_slab

HERE = Path(__file__).resolve().parent
# Captured immediately after importing the core module: no TIK was needed.
TIK_FREE_AT_IMPORT = 'tik' not in sys.modules
KINDS = ('qkv', 'out', 'mlp_up', 'mlp_down')
BLOCKS_STEPS = {'qkv': (24, 14), 'out': (21, 4), 'mlp_up': (16, 28), 'mlp_down': (21, 4)}
M_TILES = (256, 512)
HIDDEN, HEAD_DIM, HEADS, FFN, LAYERS = 5376, 128, 56, 14336, 50
ATTENTION_WIDTH = HEADS * HEAD_DIM  # 7168

# Exact per-shape geometry at M=256; independent arithmetic, not read from the
# module under test.
GEOMETRY_M256 = {
    'qkv': dict(K=5376, N=21504, K1=168, PANELS=336, STEPS=14,
                x_gm_shape=(168, 256, 32), w_gm_shape=(336, 168, 64, 32),
                y_gm_shape=(1344, 256, 16), x_bytes=1_376_256, w_bytes=115_605_504,
                y_bytes=22_020_096, panel_bytes=344_064, output_panel_bytes=65_536,
                output_i32_words=5_505_024, worst_abs=88_080_384),
    'out': dict(K=7168, N=5376, K1=224, PANELS=84, STEPS=4,
                x_gm_shape=(224, 256, 32), w_gm_shape=(84, 224, 64, 32),
                y_gm_shape=(336, 256, 16), x_bytes=1_835_008, w_bytes=38_535_168,
                y_bytes=5_505_024, panel_bytes=458_752, output_panel_bytes=65_536,
                output_i32_words=1_376_256, worst_abs=117_440_512),
    'mlp_up': dict(K=5376, N=28672, K1=168, PANELS=448, STEPS=28,
                   x_gm_shape=(168, 256, 32), w_gm_shape=(448, 168, 64, 32),
                   y_gm_shape=(1792, 256, 16), x_bytes=1_376_256, w_bytes=154_140_672,
                   y_bytes=29_360_128, panel_bytes=344_064, output_panel_bytes=65_536,
                   output_i32_words=7_340_032, worst_abs=88_080_384),
    'mlp_down': dict(K=14336, N=5376, K1=448, PANELS=84, STEPS=4,
                     x_gm_shape=(448, 256, 32), w_gm_shape=(84, 448, 64, 32),
                     y_gm_shape=(336, 256, 16), x_bytes=3_670_016, w_bytes=77_070_336,
                     y_bytes=5_505_024, panel_bytes=917_504, output_panel_bytes=65_536,
                     output_i32_words=1_376_256, worst_abs=234_881_024),
}
# Explicit M=512 numbers for the per-shape byte assertions.
X_BYTES_M512 = {'qkv': 2_752_512, 'out': 3_670_016, 'mlp_up': 2_752_512, 'mlp_down': 7_340_032}
Y_BYTES_M512 = {'qkv': 44_040_192, 'out': 11_010_048, 'mlp_up': 58_720_256, 'mlp_down': 11_010_048}


class Ptr:
    """TIK tensor stand-in; TIK indexes elements, not bytes."""

    def __init__(self, name, shape):
        self.name, self.shape = name, shape

    def __getitem__(self, coords):
        assert len(coords) == len(self.shape)
        offset = 0
        for i, length in zip(coords, self.shape):
            assert type(i) is int and 0 <= i < length
            offset = offset * length + i
        return self.name, offset


class Trace:
    """Records the emitted graph; it can never build, compile or launch anything."""

    scope_gm, scope_cbuf, scope_cbuf_out, scope_ubuf = 'global', 'local.L1', 'local.L0C', 'local.UB'

    def __init__(self, block, step):
        self.indices = iter((block, step))
        self.ops = []
        self.decls = []

    def Tik(self, *, disable_debug):
        assert disable_debug is True
        return self

    def Tensor(self, dtype, shape, *, name, scope):
        self.decls.append((name, dtype, shape, scope))
        return Ptr(name, shape)

    @contextmanager
    def for_range(self, start, end, *, block_num=None):
        value = next(self.indices)
        assert start <= value < end
        self.ops.append(('range', start, end, block_num))
        yield value

    @contextmanager
    def new_stmt_scope(self, *, disable_sync):
        self.ops.append(('scope', disable_sync))
        yield

    def _op(self, name, *args):
        self.ops.append((name, *(a.name if isinstance(a, Ptr) else a for a in args)))

    def data_move(self, *args):
        self._op('dma', *args)

    def tensor_mov(self, *args):
        self._op('writeback', *args)

    def matmul(self, *args, init_l1out):
        self._op('matmul', *args, init_l1out)


def expected_decls(M, K, N, BLOCKS):
    geometry = core.derive(M, K, N, BLOCKS)
    k1 = geometry['K1']
    return [
        ('x_gm', 'int8', (k1, M, 32), 'global'),
        ('w_gm', 'int8', (geometry['PANELS'], k1, 64, 32), 'global'),
        ('abi_aux0_gm', 'int8', (32,), 'global'),
        ('abi_aux1_gm', 'int8', (32,), 'global'),
        ('y_gm', 'int32', (N // 16, M, 16), 'global'),
        ('x_l1', 'int8', (k1, M, 32), 'local.L1'),
        ('w_l1', 'int8', (k1, 64, 32), 'local.L1'),
        ('y_l0c', 'int32', (4, M, 16), 'local.L0C'),
        ('y_ub', 'int32', (4, M, 16), 'local.UB'),
    ]


def expected_ops(M, K, N, BLOCKS, block, step):
    geometry = core.derive(M, K, N, BLOCKS)
    panel = step * BLOCKS + block
    output_panel_bytes = M * 64 * 4
    return [
        ('range', 0, BLOCKS, BLOCKS),
        ('dma', 'x_l1', 'x_gm', 0, 1, M * K // 32, 0, 0),
        ('range', 0, geometry['STEPS'], None),
        ('scope', False),
        ('dma', 'w_l1', ('w_gm', panel * (64 * K)), 0, 1, 64 * K // 32, 0, 0),
        ('matmul', 'y_l0c', 'x_l1', 'w_l1', M, K, 64, True),
        ('writeback', 'y_ub', 'y_l0c', 'm', 1, output_panel_bytes // 1024, 0, 0),
        ('dma', ('y_gm', panel * (M * 64)), 'y_ub', 0, 1, output_panel_bytes // 32, 0, 0),
    ]


class ShapeTable(unittest.TestCase):
    def test_shape_table_matches_official_fl2va_configuration(self):
        self.assertEqual(core.HIDDEN, HIDDEN)
        # hidden 5376, 56 heads x 128 head_dim = 7168, FFN 14336, 50 layers.
        self.assertEqual(ATTENTION_WIDTH, 7168)
        self.assertEqual(core.SHAPES['qkv']['K'], HIDDEN)
        self.assertEqual(core.SHAPES['qkv']['N'], 3 * ATTENTION_WIDTH)
        self.assertEqual(core.SHAPES['out']['K'], ATTENTION_WIDTH)
        self.assertEqual(core.SHAPES['out']['N'], HIDDEN)
        self.assertEqual(core.SHAPES['mlp_up']['K'], HIDDEN)
        self.assertEqual(core.SHAPES['mlp_up']['N'], 2 * FFN)
        self.assertEqual(core.SHAPES['mlp_down']['K'], FFN)
        self.assertEqual(core.SHAPES['mlp_down']['N'], HIDDEN)
        self.assertEqual(tuple(core.SHAPES), KINDS)
        self.assertEqual(core.COPIES_PER_KIND, 50)
        self.assertEqual(core.COPIES_PER_KIND, LAYERS)

    def test_shape_table_reproduces_the_audited_total_exactly(self):
        elements = {kind: spec['K'] * spec['N'] for kind, spec in core.SHAPES.items()}
        self.assertEqual(elements['qkv'], 115_605_504)
        self.assertEqual(elements['out'], 38_535_168)
        self.assertEqual(elements['mlp_up'], 154_140_672)
        self.assertEqual(elements['mlp_down'], 77_070_336)
        self.assertEqual(sum(elements.values()), core.AUDITED_BLOCK_ELEMENTS)
        self.assertEqual(core.AUDITED_BLOCK_ELEMENTS, 385_351_680)
        self.assertEqual(core.AUDITED_BLOCK_ELEMENTS * core.COPIES_PER_KIND,
                         core.AUDITED_I8_ELEMENTS)
        self.assertEqual(core.AUDITED_I8_ELEMENTS, 19_267_584_000)

    def test_choose_blocks_is_the_largest_divisor_at_most_24(self):
        self.assertEqual(core.MAX_BLOCKS, 24)
        for kind, spec in core.SHAPES.items():
            with self.subTest(kind=kind):
                panels = spec['N'] // 64
                blocks, steps = core.choose_blocks(spec['N'])
                divisors = [d for d in range(1, core.MAX_BLOCKS + 1) if panels % d == 0]
                self.assertEqual(blocks, max(divisors))
                self.assertEqual((blocks, steps), BLOCKS_STEPS[kind])
                self.assertEqual(blocks, spec['BLOCKS'])
                self.assertEqual(blocks * steps, panels)
                self.assertLessEqual(blocks, 24)
                self.assertGreaterEqual(blocks, 1)
        # Policy edge cases: never zero, always an exact divisor.
        self.assertEqual(core.choose_blocks(24 * 64), (24, 1))
        self.assertEqual(core.choose_blocks(25 * 64), (5, 5))
        self.assertEqual(core.choose_blocks(7 * 64), (7, 1))
        self.assertEqual(core.choose_blocks(64), (1, 1))

    def test_frozen_table_check_declares_expected_steps(self):
        frozen = core.FROZEN_BLOCKS_STEPS
        self.assertEqual({kind: (row['blocks'], row['steps']) for kind, row in frozen.items()},
                         BLOCKS_STEPS)
        self.assertEqual(core._frozen_table_check(), frozen)


class Schedule(unittest.TestCase):
    def test_panel_schedule_covers_every_panel_exactly_once(self):
        for kind, expected in GEOMETRY_M256.items():
            with self.subTest(kind=kind):
                panels, blocks = expected['PANELS'], core.SHAPES[kind]['BLOCKS']
                schedule = core.panel_schedule(panels, blocks)
                self.assertEqual(len(schedule), panels)
                self.assertEqual(sorted(panel for _, _, panel in schedule),
                                 list(range(panels)))
                self.assertEqual(len({panel for _, _, panel in schedule}), panels)
                self.assertEqual(len({(block, step) for block, step, _ in schedule}),
                                 blocks * expected['STEPS'])
                for block, step, panel in schedule:
                    self.assertIs(type(block), int)
                    self.assertIs(type(step), int)
                    self.assertIs(type(panel), int)
                    self.assertTrue(0 <= block < blocks)
                    self.assertTrue(0 <= step < expected['STEPS'])
                    self.assertEqual(panel, step * blocks + block)

    def test_panel_schedule_is_pure_and_rejects_bad_counts(self):
        first = core.panel_schedule(448, 16)
        second = core.panel_schedule(448, 16)
        self.assertEqual(first, second)
        self.assertIsNot(first, second)
        first.clear()
        self.assertEqual(len(core.panel_schedule(448, 16)), 448)
        for panels, blocks in ((0, 1), (336, 0), (336, 5), (84, 24),
                               (-64, 1), (336, True), (True, 1), (336, 2.0)):
            with self.subTest(panels=panels, blocks=blocks):
                with self.assertRaises(ValueError):
                    core.panel_schedule(panels, blocks)
        self.assertEqual(core.panel_schedule(336, 24),
                         core.panel_schedule(336, 24))
        self.assertEqual(len(core.panel_schedule(336, 24)), 336)


class Derivation(unittest.TestCase):
    def test_derive_gives_exact_geometry_and_bytes_for_four_shapes_at_m256(self):
        for kind, spec in core.SHAPES.items():
            expected = GEOMETRY_M256[kind]
            with self.subTest(kind=kind):
                geometry = core.derive(256, spec['K'], spec['N'], spec['BLOCKS'])
                for key in ('K1', 'PANELS', 'STEPS', 'x_gm_shape', 'w_gm_shape',
                            'y_gm_shape', 'x_bytes', 'w_bytes', 'y_bytes',
                            'panel_bytes', 'output_panel_bytes', 'output_i32_words'):
                    self.assertEqual(geometry[key], expected[key], key)
                self.assertEqual(geometry['worst_abs_accumulator_bound'], expected['worst_abs'])
                self.assertEqual(geometry['x_l1_shape'], expected['x_gm_shape'])
                self.assertEqual(geometry['w_l1_shape'], (expected['K1'], 64, 32))
                self.assertEqual(geometry['y_l0c_shape'], (4, 256, 16))
                self.assertEqual(geometry['y_ub_shape'], (4, 256, 16))
                self.assertEqual(geometry['x_bytes'], 256 * spec['K'])
                self.assertEqual(geometry['w_bytes'], spec['N'] * spec['K'])
                self.assertEqual(geometry['y_bytes'], 256 * spec['N'] * 4)
                self.assertEqual(geometry['panel_bytes'], 64 * spec['K'])
                self.assertEqual(geometry['output_panel_bytes'], 256 * 64 * 4)

    def test_derive_m256_and_m512_gm_shapes_and_bytes(self):
        for kind, spec in core.SHAPES.items():
            for M in M_TILES:
                with self.subTest(kind=kind, M=M):
                    geometry = core.derive(M, spec['K'], spec['N'], spec['BLOCKS'])
                    expected = GEOMETRY_M256[kind]
                    self.assertEqual(geometry['x_gm_shape'], (expected['K1'], M, 32))
                    self.assertEqual(geometry['w_gm_shape'], expected['w_gm_shape'])
                    self.assertEqual(geometry['y_gm_shape'],
                                     (spec['N'] // 16, M, 16))
                    self.assertEqual(geometry['x_bytes'], M * spec['K'])
                    self.assertEqual(geometry['w_bytes'],
                                     GEOMETRY_M256[kind]['w_bytes'])
                    self.assertEqual(geometry['y_bytes'], M * spec['N'] * 4)
                    self.assertEqual(geometry['panel_bytes'],
                                     GEOMETRY_M256[kind]['panel_bytes'])
                    self.assertEqual(geometry['output_panel_bytes'], M * 64 * 4)
                    self.assertEqual(geometry['output_i32_words'], M * spec['N'])
                    self.assertEqual(geometry['worst_abs_accumulator_bound'],
                                     GEOMETRY_M256[kind]['worst_abs'])
            with self.subTest(kind=kind, M=512):
                geometry = core.derive(512, spec['K'], spec['N'], spec['BLOCKS'])
                self.assertEqual(geometry['x_bytes'], X_BYTES_M512[kind])
                self.assertEqual(geometry['y_bytes'], Y_BYTES_M512[kind])
                self.assertEqual(geometry['output_panel_bytes'], 512 * 64 * 4)
                self.assertEqual(geometry['x_bytes'],
                                 2 * core.derive(256, spec['K'], spec['N'],
                                                 spec['BLOCKS'])['x_bytes'])

    def test_worst_abs_accumulator_bound_stays_inside_int32(self):
        bounds = {kind: spec['K'] * 128 * 128 for kind, spec in core.SHAPES.items()}
        self.assertEqual(bounds, {kind: row['worst_abs'] for kind, row in GEOMETRY_M256.items()})
        for kind, bound in bounds.items():
            with self.subTest(kind=kind):
                self.assertEqual(core.derive(256, *(
                    core.SHAPES[kind]['K'], core.SHAPES[kind]['N'], core.SHAPES[kind]['BLOCKS']
                ))['worst_abs_accumulator_bound'], bound)
                self.assertLess(bound, 2 ** 31)
        self.assertEqual(bounds['qkv'], 88_080_384)

    def test_derive_returns_fresh_validated_dicts(self):
        spec = core.SHAPES['qkv']
        first = core.derive(256, spec['K'], spec['N'], spec['BLOCKS'])
        first['M'] = -1
        second = core.derive(256, spec['K'], spec['N'], spec['BLOCKS'])
        self.assertEqual(second['M'], 256)
        for bad in ((0, 5376, 21504, 24), (-16, 5376, 21504, 24), (True, 5376, 21504, 24),
                    (256, 5377, 21504, 24), (256, 5376, 21503, 24), (256, 5376, 21505, 24),
                    (256, 5376, 21504, 5), (256, 5376, 21504, 0), (256, 5376, 21504, True),
                    (256, 0, 21504, 24), (256, 5376, 0, 24), (256, 5376, 21504, -1)):
            with self.subTest(args=bad):
                with self.assertRaises(ValueError):
                    core.derive(*bad)


class Description(unittest.TestCase):
    def test_describe_fields_flags_and_json_round_trip(self):
        for kind, spec in core.SHAPES.items():
            expected = GEOMETRY_M256[kind]
            with self.subTest(kind=kind):
                described = core.describe(256, spec['K'], spec['N'], spec['BLOCKS'])
                self.assertEqual(described['schema'], core.SCHEMA)
                self.assertEqual(described['kernel_name'],
                                 f"h3_convrot_i8_m256_k{spec['K']}_n{spec['N']}_b{spec['BLOCKS']}")
                self.assertEqual(described['shape_mkn'], [256, spec['K'], spec['N']])
                self.assertEqual(described['weight_shape_nk'], [spec['N'], spec['K']])
                self.assertEqual(described['gm_shapes'], {
                    'x': list(expected['x_gm_shape']), 'w': list(expected['w_gm_shape']),
                    'aux0': [32], 'aux1': [32], 'y': list(expected['y_gm_shape'])})
                self.assertEqual(described['local_shapes']['y_l0c'], [4, 256, 16])
                self.assertEqual(described['panel'], 64)
                self.assertEqual(described['columns_per_panel'], 64)
                self.assertEqual(described['k_chunk'], 32)
                self.assertEqual(described['output_tile'], 16)
                self.assertEqual(described['k_per_matmul'], spec['K'])
                self.assertEqual(described['k1'], expected['K1'])
                self.assertEqual(described['output_panels'], expected['PANELS'])
                self.assertEqual(described['block_dim'], spec['BLOCKS'])
                self.assertEqual(described['panels_per_block'], expected['STEPS'])
                self.assertEqual(described['weight_l1_reads_per_core'], expected['STEPS'])
                self.assertEqual(described['output_i32_words'], expected['output_i32_words'])
                self.assertEqual(described['gm_payload_bytes'], {
                    'x': expected['x_bytes'], 'w': expected['w_bytes'],
                    'aux0': 32, 'aux1': 32, 'y': expected['y_bytes']})
                self.assertEqual(described['explicit_bytes_per_block'], {
                    'l1_x': expected['x_bytes'], 'l1_w': expected['panel_bytes'],
                    'l0c_i32': expected['output_panel_bytes'],
                    'ub_i32': expected['output_panel_bytes']})
                self.assertEqual(described['worst_abs_accumulator_bound'], expected['worst_abs'])
                self.assertIs(described['not_compiled'], True)
                self.assertIs(described['device_validated'], False)
                self.assertIs(described['performance_measured'], False)
                self.assertIs(described['weights_loaded'], False)
                self.assertEqual(json.loads(json.dumps(described, sort_keys=True)), described)

    def test_production_descriptions_cover_all_kinds_with_unique_names(self):
        descriptions = core.production_descriptions(512)
        self.assertEqual(tuple(descriptions), KINDS)
        names = [row['kernel_name'] for row in descriptions.values()]
        self.assertEqual(len(set(names)), 4)
        self.assertEqual(descriptions['qkv']['kernel_name'],
                         'h3_convrot_i8_m512_k5376_n21504_b24')
        self.assertEqual(descriptions['out']['kernel_name'],
                         'h3_convrot_i8_m512_k7168_n5376_b21')
        self.assertEqual(descriptions['mlp_up']['kernel_name'],
                         'h3_convrot_i8_m512_k5376_n28672_b16')
        self.assertEqual(descriptions['mlp_down']['kernel_name'],
                         'h3_convrot_i8_m512_k14336_n5376_b21')
        self.assertEqual(descriptions['mlp_up']['output_panels'], 448)
        self.assertEqual(descriptions['mlp_up']['panels_per_block'], 28)
        for described in descriptions.values():
            self.assertIs(described['not_compiled'], True)
            self.assertIs(described['performance_measured'], False)
        with self.assertRaises(ValueError):
            core.production_descriptions(0)


class Emitter(unittest.TestCase):
    def test_emit_records_the_verified_fixed_shape_op_sequence(self):
        block, step = 3, 2
        for kind, spec in core.SHAPES.items():
            with self.subTest(kind=kind):
                M, K, N, blocks = 256, spec['K'], spec['N'], spec['BLOCKS']
                trace = Trace(block, step)
                instance, name, inputs, outputs = core.emit_kernel(
                    trace, M, K, N, blocks, f"test_{kind}")
                self.assertIs(instance, trace)
                self.assertEqual(name, f"test_{kind}")
                self.assertEqual([tensor.name for tensor in (*inputs, *outputs)],
                                 ['x_gm', 'w_gm', 'abi_aux0_gm', 'abi_aux1_gm', 'y_gm'])
                self.assertEqual(len(inputs), 4)
                self.assertEqual(len(outputs), 1)
                self.assertEqual(trace.decls, expected_decls(M, K, N, blocks))
                self.assertEqual(trace.ops, expected_ops(M, K, N, blocks, block, step))

    def test_emitted_assignments_cover_every_output_panel_exactly_once(self):
        M = 256
        for kind, spec in core.SHAPES.items():
            expected = GEOMETRY_M256[kind]
            with self.subTest(kind=kind):
                K, N, blocks = spec['K'], spec['N'], spec['BLOCKS']
                name = core.kernel_name_for(M, K, N, blocks)
                w_offsets, y_offsets = set(), set()
                for block, step, panel in core.panel_schedule(expected['PANELS'], blocks):
                    trace = Trace(block, step)
                    core.emit_kernel(trace, M, K, N, blocks, name)
                    w_offset = trace.ops[4][2][1]
                    y_offset = trace.ops[7][1][1]
                    self.assertEqual(w_offset, panel * 64 * K)
                    self.assertEqual(y_offset, panel * M * 64)
                    w_offsets.add(w_offset)
                    y_offsets.add(y_offset)
                self.assertEqual(sorted(w_offsets),
                                 list(range(0, N * K, 64 * K)))
                self.assertEqual(sorted(y_offsets),
                                 list(range(0, expected['PANELS'] * M * 64, M * 64)))
                self.assertEqual(len(w_offsets), expected['PANELS'])
                self.assertEqual(len(y_offsets), expected['PANELS'])

    def test_emit_m512_doubles_x_and_output_transfers(self):
        for kind, spec in core.SHAPES.items():
            with self.subTest(kind=kind):
                M, K, N, blocks = 512, spec['K'], spec['N'], spec['BLOCKS']
                trace = Trace(0, 1)
                core.emit_kernel(trace, M, K, N, blocks, f"m512_{kind}")
                self.assertEqual(trace.decls, expected_decls(M, K, N, blocks))
                ops = expected_ops(M, K, N, blocks, 0, 1)
                self.assertEqual(trace.ops, ops)
                self.assertEqual(trace.ops[1][5], M * K // 32)
                self.assertEqual(trace.ops[6][5], 512 * 64 * 4 // 1024)
                self.assertEqual(trace.ops[6][5], 128)
                self.assertEqual(trace.ops[7][5], 512 * 64 * 4 // 32)
                self.assertEqual(trace.ops[7][5], 4096)
                geometry = core.derive(M, K, N, blocks)
                self.assertEqual(geometry['x_bytes'], X_BYTES_M512[kind])
                self.assertEqual(geometry['output_panel_bytes'], 131_072)

    def test_reproduces_the_verified_fixed_shape_b05_graph_exactly(self):
        """At the verified M=16 geometry the parameterised emitter must not drift."""
        fixed = fixed_slab
        self.assertEqual((fixed.M, fixed.K, fixed.N, fixed.BLOCKS), (16, 5376, 21504, 24))
        geometry = core.derive(fixed.M, fixed.K, fixed.N, fixed.BLOCKS)
        self.assertEqual((geometry['K1'], geometry['PANELS'], geometry['STEPS']),
                         (fixed.K1, fixed.PANELS, fixed.STEPS))
        self.assertEqual(geometry['x_bytes'], fixed.X_BYTES)
        self.assertEqual(geometry['panel_bytes'], fixed.PANEL_BYTES)
        self.assertEqual(geometry['output_panel_bytes'], fixed.C_PANEL_BYTES)
        self.assertEqual(core.describe(fixed.M, fixed.K, fixed.N, fixed.BLOCKS)['gm_shapes'],
                         fixed.describe()['gm_shapes'])
        for block in range(fixed.BLOCKS):
            for step in range(fixed.STEPS):
                with self.subTest(block=block, step=step):
                    reference = Trace(block, step)
                    _, reference_name, reference_inputs, reference_outputs = \
                        fixed.emit_kernel(reference)
                    candidate = Trace(block, step)
                    _, name, inputs, outputs = core.emit_kernel(
                        candidate, fixed.M, fixed.K, fixed.N, fixed.BLOCKS, fixed.KERNEL)
                    self.assertEqual(name, reference_name)
                    self.assertEqual([tensor.name for tensor in (*inputs, *outputs)],
                                     [tensor.name for tensor in
                                      (*reference_inputs, *reference_outputs)])
                    self.assertEqual(candidate.decls, reference.decls)
                    self.assertEqual(candidate.ops, reference.ops)

    def test_emit_production_kernel_entry_point(self):
        for kind, spec in core.SHAPES.items():
            with self.subTest(kind=kind):
                trace = Trace(0, 0)
                _, name, inputs, outputs = core.emit_production_kernel(trace, kind, 256)
                self.assertEqual(name, core.kernel_name_for(
                    256, spec['K'], spec['N'], spec['BLOCKS']))
                self.assertEqual([tensor.name for tensor in (*inputs, *outputs)],
                                 ['x_gm', 'w_gm', 'abi_aux0_gm', 'abi_aux1_gm', 'y_gm'])
        for bad in ('qk', 'mlp_up_gate', '', 'QKV'):
            with self.subTest(kind=bad):
                with self.assertRaises(ValueError):
                    core.emit_production_kernel(Trace(0, 0), bad, 256)

    def test_emit_refuses_wrong_scope_name_or_unaligned_tile(self):
        spec = core.SHAPES['qkv']
        arguments = (256, spec['K'], spec['N'], spec['BLOCKS'], 'h3_test')
        trace = Trace(0, 0)
        trace.scope_cbuf_out = 'local.UB'
        with self.assertRaisesRegex(ValueError, 'L0C'):
            core.emit_kernel(trace, *arguments)
        for bad_name in (None, '', b'h3_test', 7):
            with self.subTest(name=bad_name):
                with self.assertRaises(ValueError):
                    core.emit_kernel(Trace(0, 0), 256, spec['K'], spec['N'],
                                     spec['BLOCKS'], bad_name)
        # The archived writeback length is whole KiB only when M is a multiple of 4.
        with self.assertRaisesRegex(ValueError, 'multiple of 4'):
            core.emit_kernel(Trace(0, 0), 17, spec['K'], spec['N'], spec['BLOCKS'], 'h3_test')
        with self.assertRaises(ValueError):
            core.emit_kernel(Trace(0, 0), 0, spec['K'], spec['N'], spec['BLOCKS'], 'h3_test')


class SourcePurity(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.path = Path(core.__file__)
        cls.source = cls.path.read_text(encoding='utf-8')
        cls.tree = ast.parse(cls.source)

    def test_importing_the_module_needs_no_tik_or_sdk(self):
        self.assertTrue(TIK_FREE_AT_IMPORT)
        imported = []
        for node in ast.walk(self.tree):
            if isinstance(node, ast.Import):
                imported.extend(alias.name for alias in node.names)
            elif isinstance(node, ast.ImportFrom):
                imported.append(node.module or '')
        self.assertEqual(imported, ['__future__'])

    def test_tik_is_referenced_only_inside_the_emitter(self):
        emitter = [node for node in self.tree.body
                   if isinstance(node, ast.FunctionDef) and node.name == 'emit_kernel']
        self.assertEqual(len(emitter), 1)
        enclosing = {}
        for node in self.tree.body:
            if isinstance(node, ast.FunctionDef):
                for child in ast.walk(node):
                    enclosing[id(child)] = node.name
        # Handle pass-through in the per-kind entry point is allowed; actual
        # TIK API dependence (`tik.<attr>`) must stay inside emit_kernel.
        handle_owners = {'emit_kernel', 'emit_production_kernel'}
        tik_uses = [node for node in ast.walk(self.tree)
                    if isinstance(node, ast.Attribute)
                    and isinstance(node.value, ast.Name) and node.value.id == 'tik']
        self.assertTrue(tik_uses)
        for node in tik_uses:
            self.assertEqual(enclosing[id(node)], 'emit_kernel')
        name_uses = [node for node in ast.walk(self.tree)
                     if isinstance(node, ast.Name) and node.id == 'tik']
        self.assertTrue(name_uses)
        for node in name_uses:
            self.assertIn(enclosing[id(node)], handle_owners)
        self.assertEqual({node.attr for node in tik_uses},
                         {'Tik', 'scope_gm', 'scope_cbuf', 'scope_cbuf_out', 'scope_ubuf'})

    def test_no_compiler_device_network_or_file_io_calls(self):
        forbidden_calls = {'BuildCCE', 'compile', 'exec', 'eval', 'open',
                           'Popen', 'system', 'fork', 'connect'}
        for node in ast.walk(self.tree):
            if isinstance(node, ast.Call):
                function = node.func
                name = (function.id if isinstance(function, ast.Name)
                        else function.attr if isinstance(function, ast.Attribute) else '')
                self.assertNotIn(name, forbidden_calls)
        for banned in ('BuildCCE', 'subprocess', 'socket', 'urllib', 'ctypes',
                       'os.system', 'import os', 'requests'):
            self.assertNotIn(banned, self.source)

    def test_module_docstring_states_provenance_and_unverified_status(self):
        doc = ast.get_docstring(self.tree) or ''
        for token in ('FL2VA', 'hidden 5376', '7168', '28672', 'audited',
                      '19_267_584_000', '385_351_680', 'production_kernel_plan.py',
                      'NOT compiled', 'NOT device-validated', 'performance NOT measured'):
            self.assertIn(token, doc)

    def test_public_parameterised_contract_signatures(self):
        signatures = {
            'derive': ['M', 'K', 'N', 'BLOCKS'],
            'panel_schedule': ['PANELS', 'BLOCKS'],
            'choose_blocks': ['N'],
            'describe': ['M', 'K', 'N', 'BLOCKS'],
            'emit_kernel': ['tik', 'M', 'K', 'N', 'BLOCKS', 'kernel_name'],
        }
        definitions = {node.name: node for node in self.tree.body
                       if isinstance(node, ast.FunctionDef)}
        for name, expected in signatures.items():
            with self.subTest(function=name):
                args = definitions[name].args
                self.assertEqual([argument.arg for argument in args.args], expected)
                self.assertEqual(args.vararg, None)
                self.assertEqual(args.kwarg, None)


if __name__ == '__main__':
    unittest.main()