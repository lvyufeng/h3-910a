"""Offline checks for the reference pipeline that binds packers, kernel and epilogue."""
import random
import unittest

if __package__:
    from . import projection_reference as ref
    from . import ck_epilogue_contract as epi
else:
    import projection_reference as ref
    import ck_epilogue_contract as epi

M, K, N = 4, 128, 128        # small exact fixture: two panels, two blocks


def fixture(seed=7, rows=M, k=K, n=N):
    rng = random.Random(seed)
    activation = [[rng.randint(-127, 127) for _ in range(k)] for _ in range(rows)]
    weight = [[rng.randint(-127, 127) for _ in range(k)] for _ in range(n)]
    x_scales = [rng.uniform(0.001, 0.02) for _ in range(rows)]
    w_scales = [rng.uniform(0.001, 0.02) for _ in range(n)]
    return activation, weight, x_scales, w_scales


class IntegerArithmetic(unittest.TestCase):
    def test_kernel_simulation_equals_the_plain_int32_matmul(self):
        activation, weight, _, _ = fixture()
        expected = ref.int32_matmul(activation, weight)
        simulated = ref.full_accumulator(activation, weight, k_chunk=64, blocks=2)
        self.assertEqual(simulated, expected)

    def test_k_chunk_order_never_changes_the_accumulators(self):
        activation, weight, _, _ = fixture(seed=11)
        baseline = ref.full_accumulator(activation, weight, k_chunk=K, blocks=2)
        for chunk in (32, 64):
            with self.subTest(chunk=chunk):
                self.assertEqual(ref.full_accumulator(activation, weight, chunk, 2), baseline)

    def test_each_block_owns_disjoint_panels(self):
        activation, weight, _, _ = fixture()
        first = ref.simulate_gm_kernel(activation, weight, 64, blocks=2, block=0)
        second = ref.simulate_gm_kernel(activation, weight, 64, blocks=2, block=1)
        self.assertEqual(set(first), {0})
        self.assertEqual(set(second), {1})

    def test_accumulator_bound_is_below_int32(self):
        self.assertEqual(ref.worst_accumulator_bound(14336), 14336 * 127 * 127)
        self.assertLess(ref.worst_accumulator_bound(14336), 2 ** 31 - 1)

    def test_a_shape_whose_bound_would_wrap_is_visible(self):
        self.assertGreater(ref.worst_accumulator_bound(150_000), 2 ** 31)


class OutputLayout(unittest.TestCase):
    def test_output_bytes_round_trip_through_the_verified_unpacker(self):
        accumulator = [[(row * N + column) - 1000 for column in range(N)] for row in range(M)]
        gm = ref.gm_output_bytes(accumulator, blocks=2)
        self.assertEqual(len(gm), M * N * 4)
        self.assertEqual(ref.unpack_accumulator(gm, M, N), accumulator)

    def test_output_panels_match_the_blocked_four_tiles(self):
        accumulator = [[row * 10 + column for column in range(N)] for row in range(M)]
        gm = ref.gm_output_bytes(accumulator)
        for tile in range(N // 16):
            for row in range(M):
                for lane in range(16):
                    position = ((tile * M + row) * 16 + lane) * 4
                    value = int.from_bytes(gm[position:position + 4], 'little', signed=True)
                    self.assertEqual(value, accumulator[row][tile * 16 + lane])


class EndToEnd(unittest.TestCase):
    def test_pipeline_matches_the_frozen_epilogue_contract(self):
        activation, weight, x_scales, w_scales = fixture(seed=3)
        bias = [0.001 * (index % 7 - 3) for index in range(N)]
        pipeline = ref.run_pipeline(activation, weight, x_scales, w_scales,
                                    k_chunk=64, blocks=2, bias=bias)
        direct = epi.finalize_matrix(pipeline['accumulator'], x_scales, w_scales,
                                     bias=bias, out_dtype='bf16')
        self.assertEqual(pipeline['output'], direct)

    def test_pipeline_output_is_bf16_rounded(self):
        activation, weight, x_scales, w_scales = fixture(seed=5)
        pipeline = ref.run_pipeline(activation, weight, x_scales, w_scales, 64, 2)
        for row in pipeline['output']:
            for value in row:
                self.assertEqual(value, epi.bf16(value))

    def test_accumulators_are_the_direct_product(self):
        activation, weight, x_scales, w_scales = fixture(seed=9)
        pipeline = ref.run_pipeline(activation, weight, x_scales, w_scales, 64, 2)
        self.assertEqual(pipeline['accumulator'], ref.int32_matmul(activation, weight))

    def test_contract_errors_are_constant_codes(self):
        activation, weight, x_scales, w_scales = fixture()
        cases = ((lambda: ref.run_pipeline(activation, weight, x_scales, w_scales, 48, 2),
                  'shape_or_chunk'),
                 (lambda: ref.run_pipeline(activation, weight, x_scales, w_scales, 64, 3),
                  'panels_not_divisible_by_blocks'),
                 (lambda: ref.run_pipeline(activation, weight[:63], x_scales, w_scales, 64, 2),
                  'shape_or_chunk'),
                 (lambda: ref.simulate_gm_kernel(activation, weight, 64, 2, 5),
                  'block_out_of_range'))
        for call, code in cases:
            with self.subTest(code=code), self.assertRaisesRegex(ref.PipelineError, code):
                call()

    def test_packing_never_changes_values(self):
        activation, _, _, _ = fixture(seed=13)
        encoded = ref.signed_to_bytes(activation)
        self.assertEqual(ref.bytes_to_signed(encoded),
                         [value for row in activation for value in row])
        with self.assertRaisesRegex(ref.PipelineError, 'value_out_of_i8'):
            ref.signed_to_bytes([[128]])


class ProductionShape(unittest.TestCase):
    def test_production_k_and_chunk_pass_the_same_identity(self):
        import random
        rng = random.Random(21)
        rows, k, n, chunk, blocks = 2, 5376, 256, 1344, 2
        activation = [[rng.randint(-40, 40) for _ in range(k)] for _ in range(rows)]
        weight = [[rng.randint(-40, 40) for _ in range(k)] for _ in range(n)]
        simulated = ref.full_accumulator(activation, weight, chunk, blocks)
        self.assertEqual(simulated, ref.int32_matmul(activation, weight))


class Receipt(unittest.TestCase):
    def test_committed_receipt_reproduces(self):
        import json
        from pathlib import Path
        committed = json.loads((Path(__file__).resolve().parent /
                                'projection_reference_20261208.json').read_text())
        self.assertEqual(committed, ref.pipeline_receipt())

    def test_receipt_states_the_chain_and_the_bound(self):
        receipt = ref.pipeline_receipt()
        self.assertEqual(receipt['chain'][-1], 'model values')
        self.assertTrue(receipt['bounds']['fits_without_wrap'])
        self.assertEqual(receipt['bounds']['worst_abs_accumulator_i32'], 14336 * 127 * 127)
        self.assertEqual(len(receipt['not_claimable']), 2)


if __name__ == '__main__':
    unittest.main()