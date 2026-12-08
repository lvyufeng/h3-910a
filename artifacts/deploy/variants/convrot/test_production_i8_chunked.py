"""Offline checks for the K-chunked emitter: graph shape only, nothing is built."""
from contextlib import contextmanager
import unittest

if __package__:
    from . import production_i8_chunked as core
    from . import production_l1_plan as l1plan
else:
    import production_i8_chunked as core
    import production_l1_plan as l1plan


class Ptr:
    def __init__(self, name, shape):
        self.name, self.shape = name, shape

    def __getitem__(self, coords):
        assert len(coords) == len(self.shape), (coords, self.shape)
        offset = 0
        for index, length in zip(coords, self.shape):
            assert type(index) is int and 0 <= index < length, (coords, self.shape)
            offset = offset * length + index
        return self.name, offset


class Trace:
    scope_gm, scope_cbuf, scope_cbuf_out, scope_ubuf = 'global', 'local.L1', 'local.L0C', 'local.UB'

    def __init__(self, block, step):
        self.indices = iter((block, step))
        self.ops, self.decls = [], []

    def Tik(self, *, disable_debug):
        return self

    def Tensor(self, dtype, shape, *, name, scope):
        self.decls.append((name, dtype, shape, scope))
        return Ptr(name, shape)

    @contextmanager
    def for_range(self, start, end, *, block_num=None):
        value = next(self.indices)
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


def emit(M, K, N, BLOCKS, k_chunk, block=0, step=0):
    trace = Trace(block, step)
    graph, name, inputs, outputs = core.emit_chunked_kernel(
        trace, M, K, N, BLOCKS, k_chunk, 'k')
    return trace, name, inputs, outputs


class Graph(unittest.TestCase):
    def test_declares_the_same_five_gm_tensors_and_chunked_locals(self):
        trace, _, inputs, outputs = emit(256, 5376, 21504, 24, 1344)
        names = [decl[0] for decl in trace.decls]
        self.assertEqual(names[:5], ['x_gm', 'w_gm', 'abi_aux0_gm', 'abi_aux1_gm', 'y_gm'])
        self.assertEqual(names[5:], ['x_l1', 'w_l1', 'y_l0c', 'y_ub'])
        local = {decl[0]: decl[2] for decl in trace.decls}
        self.assertEqual(local['x_l1'], (1344 // 32, 256, 32))
        self.assertEqual(local['w_l1'], (1344 // 32, 64, 32))
        self.assertEqual(len(inputs), 4)
        self.assertEqual(len(outputs), 1)

    def test_matmul_accumulates_across_chunks_and_writes_back_once(self):
        K, k_chunk = 5376, 1344
        trace, _, _, _ = emit(256, K, 21504, 24, k_chunk)
        matmuls = [op for op in trace.ops if op[0] == 'matmul']
        self.assertEqual(len(matmuls), K // k_chunk)
        self.assertEqual([op[-1] for op in matmuls], [True] + [False] * (K // k_chunk - 1))
        self.assertTrue(all(op[-3] == k_chunk for op in matmuls))
        self.assertTrue(all(op[1] == 'y_l0c' for op in matmuls))
        self.assertEqual(len([op for op in trace.ops if op[0] == 'writeback']), 1)
        moves = [op for op in trace.ops if op[0] == 'dma']
        self.assertEqual(len(moves), 2 * (K // k_chunk) + 1)   # a, b per chunk, then y

    def test_activation_and_weight_chunk_offsets_advance(self):
        M, K, k_chunk = 64, 7168, 1792
        trace, _, _, _ = emit(M, K, 5376, 21, k_chunk)
        moves = [op for op in trace.ops if op[0] == 'dma']
        a_offsets = [op[2][1] for op in moves[:-1:2]]
        b_offsets = [op[2][1] for op in moves[1:-1:2]]
        step = k_chunk * M
        self.assertEqual(a_offsets, [index * step for index in range(K // k_chunk)])
        self.assertEqual(b_offsets, [index * step for index in range(K // k_chunk)])
        self.assertEqual([m[5] for m in moves[:-1]], [M * k_chunk // 32, k_chunk * 64 // 32] * 4)

    def test_whole_k_single_chunk_reproduces_the_verified_structure(self):
        trace, _, _, _ = emit(16, 5376, 21504, 24, 5376)
        matmuls = [op for op in trace.ops if op[0] == 'matmul']
        self.assertEqual(len(matmuls), 1)
        self.assertTrue(matmuls[0][-1])
        local = {decl[0]: decl[2] for decl in trace.decls}
        self.assertEqual(local['x_l1'], (168, 16, 32))
        self.assertEqual(local['w_l1'], (168, 64, 32))


class Validation(unittest.TestCase):
    def test_rejects_chunks_that_do_not_meet_the_constraints(self):
        self.assertEqual(5376 % 512, 256)                 # does not divide K
        self.assertEqual(100 % 32, 4)                     # not a K granularity multiple
        for M, K, N, B, k_chunk in ((256, 5376, 21504, 24, 512),
                                    (256, 5376, 21504, 24, 100),
                                    (256, 5376, 21504, 24, -1),
                                    (256, 5376, 21504, 24, 0),
                                    (2, 5376, 21504, 24, 1344)):
            with self.subTest(M=M, k_chunk=k_chunk), self.assertRaises(ValueError):
                emit(M, K, N, B, k_chunk)
            with self.subTest(M=M, k_chunk=k_chunk, describe=True), self.assertRaises(ValueError):
                core.describe_chunked(M, K, N, B, k_chunk)

    def test_rejects_chunks_above_the_proven_l1_budget(self):
        self.assertEqual(14336 % 896, 0)
        self.assertGreater(576 * 896, core.PROVEN_L1_BYTES)
        with self.assertRaisesRegex(ValueError, 'exceed the proven budget'):
            emit(512, 14336, 5376, 21, 896)
        trace, _, _, _ = emit(512, 14336, 5376, 21, 512)
        self.assertTrue(trace.ops)

    def test_explicit_budget_is_honoured(self):
        with self.assertRaisesRegex(ValueError, 'exceed the proven budget'):
            core.emit_chunked_kernel(Trace(0, 0), 256, 5376, 21504, 24, 1344, 'k',
                                     l1_budget=1024)


class Description(unittest.TestCase):
    def test_bytes_and_status_are_stated(self):
        described = core.describe_chunked(256, 5376, 21504, 24, 1344)
        self.assertEqual(described['k_chunks'], 4)
        self.assertEqual(described['l1_activation_bytes'], 256 * 1344)
        self.assertEqual(described['l1_weight_bytes'], 64 * 1344)
        self.assertEqual(described['l1_total_bytes'], 430_080)
        self.assertEqual(described['l1_total_bytes'], core.PROVEN_L1_BYTES)
        self.assertEqual(described['l1_budget_bytes'], core.PROVEN_L1_BYTES)
        self.assertTrue(described['within_proven_budget'])
        self.assertTrue(described['not_compiled'])
        self.assertFalse(described['device_validated'])
        self.assertFalse(described['performance_measured'])
        self.assertFalse(described['weights_loaded'])
        self.assertIn('_kc1344', described['kernel_name'])

    def test_planned_chunks_all_fit_and_describe_reproduces(self):
        widths = {'qkv': 21504, 'out': 5376, 'mlp_up': 28672, 'mlp_down': 5376}
        blocks = {'qkv': 24, 'out': 21, 'mlp_up': 16, 'mlp_down': 21}
        for name, K in l1plan.SHAPES.items():
            for M in (64, 128, 256, 512):
                chosen = l1plan.schedule(M, K)
                described = core.describe_chunked(M, K, widths[name], blocks[name],
                                                  chosen['k_chunk'])
                with self.subTest(shape=name, M=M):
                    self.assertTrue(described['within_proven_budget'])
                    self.assertEqual(described['k_chunks'] * described['k_chunk'], K)
                    self.assertEqual(described['l1_total_bytes'], chosen['l1_bytes'])


if __name__ == '__main__':
    unittest.main()