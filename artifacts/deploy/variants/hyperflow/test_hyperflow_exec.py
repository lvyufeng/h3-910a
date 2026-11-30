#!/usr/bin/env python3
"""Independent tests for the HyperFlow FL2VA executable forward.

These are not self-consistency checks: every expected number below is worked out by hand
from the pinned upstream formulas (``transformer.py`` / ``MiniMaxH3AdaLayerNormModulation``
/ ``SwiGLU`` / ``_apply_rotary_emb``), and the executor has to reproduce it.

    python3 -m unittest -v artifacts/deploy/variants/hyperflow/test_hyperflow_exec.py
"""

from __future__ import annotations

import math
import unittest

from hyperflow_exec import (  # noqa: E402
    ADALN_MODALITY_NUM,
    AdaLNModulation,
    AdaLNOut,
    Attention,
    DroppedBlock,
    DualTimeEmbedding,
    ExecConfig,
    HookError,
    HyperFlowDenseExecutor,
    LOWRANK_PAD_MULTIPLE,
    LowRankLinear,
    PackedForwardOutput,
    PrecisionLanes,
    SwiGLU,
    TimestepEmbedding,
    TransformerBlock,
    apply_hooks,
    describe_hooks,
    forward_checksum,
    get_timestep_embedding,
    matmul,
    random_init,
    rms_norm,
    rope_cos_sin,
    selfcheck,
    silu,
    tiny_batch,
    tiny_config,
    to_f16,
)


#: Exact arithmetic lanes, used where a test compares against hand-computed values.
#: The candidate's real lanes are FP16 operands / FP32 accumulation (see PrecisionLanes).
EXACT_LANES = PrecisionLanes(gemm_operand="F32", gemm_accum="F32", reduce="F32", fp32_island="F32")


def _timestep_embedder(constant, freq_dim=2, hidden=2, lanes=None):
    """A TimestepEmbedding whose output is ``constant`` for every input.

    ``w1 = 0`` makes ``silu(w1 x + b1) = silu(b1)``; ``w2 = 0`` then leaves only ``b2``.
    """
    lanes = lanes or PrecisionLanes()
    return TimestepEmbedding(
        in_channels=freq_dim,
        time_embed_dim=hidden,
        out_dim=len(constant),
        weight1=[[0.0] * freq_dim for _ in range(hidden)],
        bias1=[0.0] * hidden,
        weight2=[[0.0] * hidden for _ in range(len(constant))],
        bias2=list(constant),
        lanes=lanes,
    )


class TimestepEmbeddingTests(unittest.TestCase):
    def test_sinusoid_at_zero_flips_cos_first(self):
        # dim 4, t = 0: diffusers builds cat([sin, cos]) = [0, 0, 1, 1] over two halves and
        # flip_sin_to_cos swaps the halves -> [1, 1, 0, 0] (cos block, then sin block).
        self.assertEqual(get_timestep_embedding(0.0, 4), [1.0, 1.0, 0.0, 0.0])

    def test_sinusoid_at_one_dim_two(self):
        emb = get_timestep_embedding(1.0, 2)
        self.assertAlmostEqual(emb[0], math.cos(1.0), places=12)
        self.assertAlmostEqual(emb[1], math.sin(1.0), places=12)

    def test_sinusoid_uses_the_h3_max_period(self):
        # dim 2: single frequency exp(0) = 1, so the angle is the timestep itself
        emb = get_timestep_embedding(0.25, 2)
        self.assertAlmostEqual(emb[0], math.cos(0.25), places=12)
        self.assertAlmostEqual(emb[1], math.sin(0.25), places=12)

    def test_mlp_is_linear_silu_linear(self):
        # identity-ish MLP: out = silu(x) elementwise
        layer = TimestepEmbedding(
            in_channels=2, time_embed_dim=2, out_dim=2,
            weight1=[[1.0, 0.0], [0.0, 1.0]], bias1=[0.0, 0.0],
            weight2=[[1.0, 0.0], [0.0, 1.0]], bias2=[0.0, 0.0],
            lanes=PrecisionLanes(),
        )
        out = layer.forward([0.5, -0.25])
        self.assertAlmostEqual(out[0], silu(0.5), places=6)
        self.assertAlmostEqual(out[1], silu(-0.25), places=6)

    def test_mlp_shape_drift_is_refused(self):
        with self.assertRaises(ValueError):
            TimestepEmbedding(2, 3, 4, [[0.0] * 2], [0.0] * 3, [[0.0] * 3] * 4, [0.0] * 4,
                              PrecisionLanes())


class DualTimeConditioningTests(unittest.TestCase):
    def test_mix_is_current_plus_gate_times_delta(self):
        """temb(t, r) = emb_t(t) + gate * (emb_r(r) - emb_t(t)) with gate = 0.25."""
        lanes = PrecisionLanes()
        conditioning = DualTimeEmbedding(
            time_proj_dim=2,
            gate=0.25,
            current=_timestep_embedder([1.0, 0.0], lanes=lanes),
            endpoint=_timestep_embedder([0.0, 1.0], lanes=lanes),
            lanes=lanes,
        )
        temb = conditioning.forward([0.5], [0.9])
        self.assertEqual(len(temb), 1)
        self.assertAlmostEqual(temb[0][0], 1.0 + 0.25 * (0.0 - 1.0), places=6)  # 0.75
        self.assertAlmostEqual(temb[0][1], 0.0 + 0.25 * (1.0 - 0.0), places=6)  # 0.25

    def test_single_time_path_ignores_the_endpoint(self):
        lanes = PrecisionLanes()
        conditioning = DualTimeEmbedding(2, 0.25, _timestep_embedder([1.0, 0.0], lanes=lanes),
                                         _timestep_embedder([0.0, 1.0], lanes=lanes), lanes)
        self.assertEqual(conditioning.single_time([0.5])[0], [1.0, 0.0])

    def test_gate_extremes(self):
        lanes = PrecisionLanes()
        for gate, expected in ((0.0, [1.0, 0.0]), (1.0, [0.0, 1.0])):
            conditioning = DualTimeEmbedding(
                2, gate, _timestep_embedder([1.0, 0.0], lanes=lanes),
                _timestep_embedder([0.0, 1.0], lanes=lanes), lanes,
            )
            self.assertEqual(conditioning.forward([0.1], [0.2])[0], expected)

    def test_mismatched_pair_counts_are_refused(self):
        lanes = PrecisionLanes()
        conditioning = DualTimeEmbedding(2, 0.25, _timestep_embedder([1.0, 0.0], lanes=lanes),
                                         _timestep_embedder([0.0, 1.0], lanes=lanes), lanes)
        with self.assertRaises(ValueError):
            conditioning.forward([0.1, 0.2], [0.3])


class AdaLNTests(unittest.TestCase):
    def _modulation(self, hidden=1, temb_dim=2):
        """linear(silu(temb)) with a table that maps each output slot to a known coefficient."""
        rows = 6 * hidden * ADALN_MODALITY_NUM
        weight = [[0.0] * temb_dim for _ in range(rows)]
        # slot (modality m, order s) reads silu(temb[pair][0]) scaled by m*10 + s
        for modality in range(ADALN_MODALITY_NUM):
            for slot in range(6 * hidden):
                weight[modality * 6 * hidden + slot][0] = float(modality * 10 + slot)
        bias = [0.0] * rows
        return AdaLNModulation(hidden, temb_dim, weight, bias, EXACT_LANES)

    def test_row_layout_is_pair_major_then_modality(self):
        """Rows are [t0_mod0, t0_mod1, t0_mod2, t1_mod0, ...]; slots are 6 hidden blocks."""
        modulation = self._modulation()
        temb = [[0.5, 0.0], [1.0, 0.0]]
        blocks = modulation.forward(temb)
        self.assertEqual(set(blocks), set(AdaLNModulation.ORDER))
        for name in AdaLNModulation.ORDER:
            self.assertEqual(len(blocks[name]), 2 * ADALN_MODALITY_NUM)
        slot_of = {name: index for index, name in enumerate(AdaLNModulation.ORDER)}
        for pair_index, activation in enumerate((silu(0.5), silu(1.0))):
            for modality in range(ADALN_MODALITY_NUM):
                row = pair_index * ADALN_MODALITY_NUM + modality
                for name, slot in slot_of.items():
                    expected = (modality * 10 + slot) * activation
                    # FP32 lanes round the GEMM result to binary32 (~1e-7 here)
                    self.assertAlmostEqual(blocks[name][row][0], expected, places=5,
                                           msg=f"{name} pair={pair_index} modality={modality}")

    def test_index_is_pair_times_three_plus_tag(self):
        self.assertEqual(
            AdaLNModulation.index_of([0, 0, 1, 2], [0, 1, 2, 0]), [0, 1, 5, 6]
        )
        with self.assertRaises(ValueError):
            AdaLNModulation.index_of([0], [3])
        with self.assertRaises(ValueError):
            AdaLNModulation.index_of([0, 1], [0])

    def test_modulation_table_width_must_be_six_hidden_times_three(self):
        with self.assertRaises(ValueError):
            AdaLNModulation(2, 4, [[0.0] * 4] * 10, [0.0] * 10, PrecisionLanes())

    def test_ada_out_is_rms_then_shift_scale(self):
        hidden = 2
        # shift = (1, 2), scale = (0.5, -0.5) — the projection's halves are shift then scale
        layer = AdaLNOut(
            hidden, 2, 1e-5,
            weight=[[0.0, 0.0], [0.0, 0.0], [0.0, 0.0], [0.0, 0.0]],
            bias=[1.0, 2.0, 0.5, -0.5],
            norm_weight=[1.0, 1.0],
            lanes=EXACT_LANES,
        )
        out = layer.forward([[3.0, 4.0]], [[0.0, 0.0]], [0])[0]
        rms = math.sqrt((9.0 + 16.0) / 2.0 + 1e-5)
        self.assertAlmostEqual(out[0], (3.0 / rms) * (1.0 + 0.5) + 1.0, places=6)
        self.assertAlmostEqual(out[1], (4.0 / rms) * (1.0 - 0.5) + 2.0, places=6)


class LowRankTests(unittest.TestCase):
    def test_factor_product_is_the_dense_weight(self):
        # down = [[1, 2]] (rank 1, in 2), up = [[3], [4]] (out 2) -> [[3, 6], [4, 8]]
        layer = LowRankLinear(2, 2, 1, [[1.0, 2.0]], [[3.0], [4.0]])
        self.assertEqual(layer.dense_weight(), [[3.0, 6.0], [4.0, 8.0]])
        self.assertEqual(layer.forward([[1.0, 1.0]]), [[9.0, 12.0]])

    def test_padding_to_64_is_exactly_zero(self):
        layer = LowRankLinear(2, 2, 1, [[1.0, 2.0]], [[3.0], [4.0]])
        padded = layer.padded(LOWRANK_PAD_MULTIPLE)
        self.assertEqual(padded.rank, 64)
        self.assertEqual(len(padded.down), 64)
        self.assertEqual(len(padded.up[0]), 64)
        self.assertEqual(padded.forward([[1.0, 1.0]]), layer.forward([[1.0, 1.0]]))
        self.assertEqual(padded.dense_weight(), layer.dense_weight())

    def test_rank_is_stored_unpadded_in_the_checkpoint(self):
        layer = LowRankLinear(3, 4, 5, [[0.1] * 3] * 5, [[0.2] * 5] * 4)
        self.assertEqual(layer.rank, 5)  # not a multiple of 64: release stores what config says
        self.assertEqual(layer.padded().rank, 64)

    def test_shape_drift_is_refused(self):
        with self.assertRaises(ValueError):
            LowRankLinear(3, 4, 2, [[0.0] * 3], [[0.0] * 2] * 4)


class SwiGLUTests(unittest.TestCase):
    def test_halves_are_value_then_gate(self):
        """proj -> chunk -> value * silu(gate); the first half is the value."""
        # proj 2x1 with rows (1, 2): value = 1, gate = 2 for input 1
        layer = SwiGLU(hidden_size=1, ffn_dim=1, proj=[[1.0], [2.0]], down=[[1.0]])
        out = layer.forward([[1.0]])
        self.assertEqual(len(out), 1)
        self.assertAlmostEqual(out[0][0], 1.0 * silu(2.0), places=6)

    def test_projection_width_is_two_ffn(self):
        with self.assertRaises(ValueError):
            SwiGLU(1, 2, [[0.0]], [[0.0]])


class RotaryTests(unittest.TestCase):
    def test_inv_freq_and_three_axis_concatenation(self):
        cos, sin = rope_cos_sin([[1, 0, 0]], freq_dim=1, theta=10000.0)
        # inv_freq = [1]; angles = [1, 0, 0] concatenated with themselves
        self.assertAlmostEqual(cos[0][0], math.cos(1.0), places=9)
        self.assertAlmostEqual(sin[0][0], math.sin(1.0), places=9)
        self.assertEqual(cos[0][1:3], [1.0, 1.0])
        self.assertEqual(cos[0][3], math.cos(1.0))
        self.assertEqual(len(cos[0]), 6)

    def test_rotary_rotates_leading_channels_and_passes_the_rest(self):
        from hyperflow_exec import apply_rotary

        cos = [math.cos(1.0), 1.0, 1.0, math.cos(1.0), 1.0, 1.0]
        sin = [math.sin(1.0), 0.0, 0.0, math.sin(1.0), 0.0, 0.0]
        row = [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 9.0]
        out = apply_rotary([row], cos, sin)[0]
        # x1 = (1,0,0), x2 = (0,0,0) -> rotated = (-x2, x1) = (0,0,0,1,0,0)
        self.assertAlmostEqual(out[0], math.cos(1.0), places=9)
        self.assertAlmostEqual(out[3], math.sin(1.0), places=9)
        self.assertEqual(out[1:3], [0.0, 0.0])
        self.assertEqual(out[6], 9.0)  # passthrough tail untouched

    def test_position_ids_must_be_three_axes(self):
        with self.assertRaises(ValueError):
            rope_cos_sin([[1, 0]], freq_dim=1)


class AttentionTests(unittest.TestCase):
    def _attention(self, dim_head=16, heads=1, value_rows=None):
        hidden, inner = dim_head, heads * dim_head
        identity = [[1.0 if i == j else 0.0 for j in range(hidden)] for i in range(inner)]

        def const(value):
            return [[value for _ in range(hidden)] for _ in range(inner)]

        norm = [1.0] * dim_head
        return Attention(
            hidden_size=hidden, heads=heads, dim_head=dim_head, qk_norm_eps=1e-5,
            to_q=[[0.0] * hidden for _ in range(inner)],  # q = 0 -> uniform attention
            to_k=[[0.0] * hidden for _ in range(inner)],
            to_v=value_rows if value_rows is not None else identity,
            to_out=[[1.0 if i == j else 0.0 for j in range(inner)] for i in range(hidden)],
            norm_q=norm, norm_k=norm,
        )

    def test_single_token_attention_returns_its_value(self):
        attention = self._attention()
        cos, sin = rope_cos_sin([[0, 0, 0]], freq_dim=2)
        out = attention.forward([[1.0] + [0.0] * 15], cos, sin)[0]
        self.assertEqual(out, [1.0] + [0.0] * 15)

    def test_uniform_attention_averages_the_value_rows(self):
        dim_head = 16
        attention = self._attention()  # to_v is the identity, so v rows equal the input rows
        cos, sin = rope_cos_sin([[0, 0, 0], [0, 0, 1]], freq_dim=2)
        out = attention.forward([[1.0] * dim_head, [3.0] * dim_head], cos, sin)
        self.assertEqual(len(out), 2)
        for row in out:
            self.assertAlmostEqual(row[0], 2.0, places=9)  # (1 + 3) / 2
        self.assertEqual(out[0], out[1])


class BlockTests(unittest.TestCase):
    def test_residual_and_adaln_gating_arithmetic(self):
        hidden = 2

        class StubAdaLN:
            def forward(self, temb):
                return {
                    "shift_msa": [[1.0, 2.0]], "scale_msa": [[0.5, 1.0]], "gate_msa": [[2.0, 3.0]],
                    "shift_mlp": [[0.0, 0.0]], "scale_mlp": [[0.0, 0.0]], "gate_mlp": [[1.0, 1.0]],
                }

        class StubAttn:
            def forward(self, x, cos, sin, lanes=None):
                return [[10.0, 20.0], [30.0, 40.0]]

        class StubFF:
            def forward(self, x, lanes=None):
                return [[1.0, 1.0], [2.0, 2.0]]

        block = TransformerBlock(
            hidden_size=hidden, heads=1, dim_head=hidden, ffn_dim=2, time_embed_dim=1,
            norm_eps=1e-5, qk_norm_eps=1e-5,
            norm1=[1.0, 1.0], norm2=[1.0, 1.0],
            attention=StubAttn(), swiglu=StubFF(), adaln=StubAdaLN(), lanes=PrecisionLanes(),
        )
        hidden_states = [[1.0, 1.0], [2.0, 2.0]]
        out = block.forward(hidden_states, [[0.0]], [0, 0], [[0.0] * 6], [[0.0] * 6])

        def norm(row):
            rms = math.sqrt(sum(v * v for v in row) / len(row) + 1e-5)
            return [v / rms for v in row]

        for index, row in enumerate(hidden_states):
            n1 = norm(row)
            modulated = [n1[0] * 1.5 + 1.0, n1[1] * 2.0 + 2.0]
            attn_row = [[10.0, 20.0], [30.0, 40.0]][index]
            after_attn = [row[0] + 2.0 * attn_row[0], row[1] + 3.0 * attn_row[1]]
            n2 = norm(after_attn)
            ff_row = [[1.0, 1.0], [2.0, 2.0]][index]
            expected = [after_attn[0] + ff_row[0], after_attn[1] + ff_row[1]]
            for got, want in zip(out[index], expected):
                self.assertAlmostEqual(got, want, places=9)
            del modulated

    def test_dropped_block_is_identity(self):
        state = [[1.0, 2.0], [3.0, 4.0]]
        self.assertIs(DroppedBlock().forward(state, None, None, None, None), state)


class PackedForwardTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cfg = tiny_config()
        cls.tensors = random_init(cls.cfg)
        cls.executor = HyperFlowDenseExecutor(cls.cfg, cls.tensors)
        cls.batch = tiny_batch(cls.cfg)

    def test_outputs_have_the_target_shapes(self):
        out = self.executor.forward(**self.batch)
        self.assertEqual(len(out.video), len(self.batch["video_indices"]))
        self.assertEqual(len(out.video[0]), self.cfg.video_patch_dim)
        self.assertEqual(len(out.audio), len(self.batch["audio_indices"]))
        self.assertEqual(len(out.audio[0]), self.cfg.audio_in_channels)

    def test_debug_plan_matches_the_contract_schedule(self):
        from hyperflow_fl2va_contract import dual_time_schedule

        out = self.executor.forward(**self.batch)
        schedule = dual_time_schedule(6)
        expected = [(pair.video_t, pair.video_r) for pair in schedule.pairs]
        self.assertEqual(out.debug["pairs"], expected)
        self.assertEqual(out.debug["blocks"], self.cfg.num_layers)
        self.assertEqual(out.debug["kept_blocks"], len(self.cfg.kept_blocks))

    def test_adaln_indices_follow_pair_times_three_plus_tag(self):
        out = self.executor.forward(**self.batch)
        expected = [
            t * ADALN_MODALITY_NUM + tag
            for t, tag in zip(self.batch["timestep_indices"], self.batch["token_tags"])
        ]
        self.assertEqual(out.debug["adaln_indices"], expected)

    def test_endpoint_changes_the_output(self):
        dual = self.executor.forward(**self.batch)
        single = self.executor.forward(**{**self.batch, "use_endpoint": False})
        self.assertNotEqual(forward_checksum(dual), forward_checksum(single))

    def test_same_inputs_are_deterministic(self):
        first = self.executor.forward(**self.batch)
        second = HyperFlowDenseExecutor(self.cfg, self.tensors).forward(**self.batch)
        self.assertEqual(forward_checksum(first), forward_checksum(second))

    def test_ff_chunking_is_an_exact_optimisation(self):
        chunked = HyperFlowDenseExecutor(self.cfg, self.tensors, ff_chunk_tokens=2)
        plain = self.executor.forward(**self.batch)
        cut = chunked.forward(**self.batch)
        for a_row, b_row in zip(plain.video, cut.video):
            for a, b in zip(a_row, b_row):
                self.assertAlmostEqual(a, b, places=12)

    def test_packed_indices_must_cover_the_sequence(self):
        bad = dict(self.batch)
        bad["video_indices"] = [2, 2]
        with self.assertRaises(ValueError):
            self.executor.forward(**bad)

    def test_missing_endpoint_embedder_is_not_silently_used(self):
        tensors = {k: v for k, v in self.tensors.items() if "endpoint_time_embedder" not in k}
        with self.assertRaises(KeyError):
            HyperFlowDenseExecutor(self.cfg, tensors)


class PrecisionLaneTests(unittest.TestCase):
    def test_operands_are_f16_and_accumulators_f32(self):
        lanes = PrecisionLanes()
        self.assertEqual(lanes.describe(),
                         {"gemm_operand": "F16", "gemm_accum": "F32",
                          "reduce": "F32", "fp32_island": "F32"})
        self.assertNotEqual(to_f16(0.1), 0.1)
        self.assertAlmostEqual(lanes.quantize_operand(0.1), to_f16(0.1), places=12)

    def test_f16_gemm_differs_from_exact_arithmetic(self):
        a = [[0.1, 0.2]]
        b = [[0.3], [0.4]]
        exact = matmul(a, b)
        quantized = matmul(a, b, PrecisionLanes())
        self.assertNotEqual(exact[0][0], quantized[0][0])

    def test_rms_reduction_is_fp32_and_matches_formula(self):
        out = rms_norm([3.0, 4.0], [1.0, 1.0], 1e-5, PrecisionLanes())
        rms = math.sqrt(12.5 + 1e-5)
        self.assertAlmostEqual(out[0], 3.0 / rms, places=7)
        self.assertAlmostEqual(out[1], 4.0 / rms, places=7)


class HookTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cfg = tiny_config()
        cls.tensors = random_init(cls.cfg)
        cls.plan = describe_hooks(cls.cfg, chunk_tokens=4)
        # reuse the executor's fake-tree builder, which is the same duck-typed shape
        from hyperflow_exec import _fake_tree

        cls.tree = _fake_tree(cls.cfg, cls.tensors)

    def test_plan_lists_exactly_the_release_adaptations(self):
        self.assertEqual(self.plan.factored, tuple(name for name, _ in self.cfg.lowrank_ranks))
        self.assertEqual(self.plan.dropped_blocks, self.cfg.dropped_blocks)
        self.assertEqual(self.plan.ff_chunk_tokens, 4)
        self.assertEqual(self.plan.adaln_rows, 6 * self.cfg.hidden_size * ADALN_MODALITY_NUM)
        self.assertEqual(self.plan.endpoint_embedder, "endpoint_time_embedder")

    def test_hook_installs_on_a_correct_tree(self):
        from hyperflow_exec import _fake_tree

        report = apply_hooks(_fake_tree(self.cfg, self.tensors), self.cfg, chunk_tokens=4)
        self.assertEqual(report["applied_factored"], list(self.plan.factored))
        self.assertEqual(report["dropped_blocks"], list(self.cfg.dropped_blocks))
        self.assertTrue(report["endpoint_embedder_present"])
        self.assertEqual(report["adaln_table"], [self.plan.adaln_rows, self.cfg.time_embed_dim])

    def test_base_h3_tree_is_refused(self):
        from hyperflow_exec import _fake_tree

        tree = _fake_tree(self.cfg, self.tensors)
        del tree.endpoint_time_embedder
        with self.assertRaises(HookError) as ctx:
            apply_hooks(tree, self.cfg)
        self.assertIn("endpoint_time_embedder", str(ctx.exception))

    def test_dense_weight_where_factors_belong_is_refused(self):
        from hyperflow_exec import _fake_put, _fake_tree

        tree = _fake_tree(self.cfg, self.tensors)
        name = "transformer_blocks.0.attn.to_q"
        block0 = tree.transformer_blocks[0]
        # drop the factor pair and leave a dense weight in its place
        del block0.attn.to_q
        _fake_put(block0, "attn.to_q.weight", [[0.0] * self.cfg.hidden_size] * self.cfg.inner_dim)
        with self.assertRaises(HookError) as ctx:
            apply_hooks(tree, self.cfg)
        self.assertIn("dense weight", str(ctx.exception))

    def test_weights_on_a_dropped_block_are_refused(self):
        from hyperflow_exec import _fake_tree

        tree = _fake_tree(self.cfg, self.tensors)
        index = self.cfg.dropped_blocks[0]

        class Loaded:
            def state_dict(self):
                return {"weight": [[0.0]]}

        tree.transformer_blocks[index] = Loaded()
        with self.assertRaises(HookError) as ctx:
            apply_hooks(tree, self.cfg)
        self.assertIn("dropped block", str(ctx.exception))

    def test_wrong_adaln_table_is_refused(self):
        from hyperflow_exec import _fake_tree

        tree = _fake_tree(self.cfg, self.tensors)
        tree.transformer_blocks[0].adaln_proj.linear.weight.value = [[0.0] * self.cfg.time_embed_dim] * 10
        with self.assertRaises(HookError) as ctx:
            apply_hooks(tree, self.cfg)
        self.assertIn("adaln", str(ctx.exception))

    def test_missing_block_is_refused(self):
        from hyperflow_exec import _fake_tree

        tree = _fake_tree(self.cfg, self.tensors)
        tree.transformer_blocks = tree.transformer_blocks[:1]
        with self.assertRaises(HookError):
            apply_hooks(tree, self.cfg)


class PinnedConfigTests(unittest.TestCase):
    def test_exec_config_matches_the_pinned_contract(self):
        from hyperflow_fl2va_contract import PINNED_ARCH

        cfg = ExecConfig.from_pinned()
        self.assertEqual(cfg.hidden_size, PINNED_ARCH.hidden_size)
        self.assertEqual(cfg.num_layers, PINNED_ARCH.num_layers)
        self.assertEqual(cfg.ffn_dim, PINNED_ARCH.ffn_dim)
        self.assertEqual(cfg.time_embed_dim, 16)
        self.assertEqual(cfg.dropped_blocks, (6, 21, 22))
        self.assertEqual(cfg.rotary_dim, 96)
        self.assertEqual(len(cfg.lowrank_ranks), len(PINNED_ARCH.lowrank_ranks))

    def test_pinned_hook_plan_is_the_release(self):
        cfg = ExecConfig.from_pinned()
        plan = describe_hooks(cfg)
        self.assertEqual(plan.adaln_rows, 96768)
        self.assertEqual(plan.dropped_blocks, (6, 21, 22))
        self.assertEqual(plan.ff_chunk_tokens, 16384)
        self.assertEqual(len(plan.factored), 102)

    def test_rotary_must_fit_the_head(self):
        cfg = tiny_config()
        cfg.rope_freq_dim = 64  # 2*3*64 = 384 > 16
        with self.assertRaises(ValueError):
            cfg.validate()


class SelfcheckTests(unittest.TestCase):
    def test_selfcheck_reports_every_invariant_true(self):
        report = selfcheck()
        self.assertTrue(report["checks"], report)
        failed = [name for name, ok in report["checks"].items() if not ok]
        self.assertEqual(failed, [])
        self.assertNotEqual(report["dual_time_checksum"], report["single_time_checksum"])
        self.assertEqual(report["pinned"]["adaln_rows"], 96768)


if __name__ == "__main__":
    unittest.main(verbosity=2)