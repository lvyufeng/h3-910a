#!/usr/bin/env python3
"""Tests for the HyperFlow checkpoint-faithful TP plan and the executable prototype.

Runs on the dependency interpreter (NumPy only, no torch):

    /Users/lvyufeng/.dsh/dsh-runtimes/dsh-primary-runtime/dependencies/python/bin/python3 \
        -m unittest -v test_hyperflow_tp.py

Coverage:
* real 708-tensor plan: exact coverage, per-rank bytes, policy histogram, FP32 replicas,
  rank-64 padded lowrank runtime shapes, fail-closed unknown/indivisible cases, and the
  contract cross-check (which under-counts and says why);
* conservative boundary: fit / fail-closed, no CPU offload;
* R321 divergence receipt preserved and the divergence comparator;
* executable layer parity: sharded linear / packed SwiGLU / low-rank / AdaLN / head-sharded
  attention / full block each equal the dense reference in FP64, with fake collectives;
* checkpoint round-trip: dense -> shards -> dense is exact, including the zero-padded rank.
"""

from __future__ import annotations

import json
import math
import types
import unittest

import numpy as np

import hyperflow_tp as tp
from hyperflow_fl2va_contract import PINNED_ARCH


def tiny_arch(*, heads: int = 2, head_dim: int = 4, hidden: int = 8, ffn: int = 16,
              lowrank: tuple[tuple[str, int], ...] = ()) -> types.SimpleNamespace:
    return types.SimpleNamespace(
        hidden_size=hidden,
        num_layers=2,
        num_refiner_layers=1,
        num_attention_heads=heads,
        attention_head_dim=head_dim,
        ffn_dim=ffn,
        in_channels=4,
        audio_in_channels=8,
        patch_size=(1, 1, 1),
        text_dim=8,
        freq_dim=8,
        time_embed_hidden_dim=8,
        time_embed_dim=4,
        rope_freq_dim=2,
        rope_theta=10000.0,
        norm_eps=1e-5,
        qk_norm_eps=1e-5,
        final_norm_eps=1e-5,
        hyperflow_gate=0.25,
        dropped_blocks=(),
        lowrank_ranks=lowrank,
    )


class RealPlanTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tp1 = tp.build_plan(1)
        cls.tp8 = tp.build_plan(8)

    def test_tp1_is_the_whole_checkpoint(self):
        report = self.tp1.bytes_report()
        self.assertEqual(report["tensors"], 708)
        self.assertEqual(report["checkpoint_bytes"], 27433807488)
        self.assertEqual(report["bytes_per_rank"], 27433807488)
        self.assertEqual(report["policies"], {"replicate": 708})
        self.assertTrue(self.tp1.validate()["ok"])

    def test_tp8_plan_is_valid_balanced_and_bounded(self):
        report = self.tp8.bytes_report()
        self.assertTrue(self.tp8.validate()["ok"])
        self.assertEqual(report["world_size"], 8)
        self.assertEqual(report["tensors"], 708)
        self.assertEqual(report["mib_per_rank"], 4640)
        self.assertAlmostEqual(report["reduction_vs_tp1"], 0.8226, places=4)
        self.assertEqual(len({self.tp8.rank_bytes(r) for r in range(8)}), 1)
        # replicated: token refiner + norms/islands that are not block linears
        self.assertEqual(report["replicated_bytes_per_rank"], 1624319616)

    def test_policy_histogram_is_the_expected_split(self):
        self.assertEqual(self.tp8.bytes_report()["policies"], {
            "colwise/heads": 90,
            "colwise/packed_swiglu": 30,
            "colwise/rows": 102,
            "replicate": 277,
            "rowwise/features": 162,
            "rowwise_split_input/features": 47,
        })

    def test_fp32_islands_are_replicated_and_preserved(self):
        islands = [e for e in self.tp8.entries if e.role == "FP32"]
        self.assertEqual(len(islands), 16)
        self.assertTrue(all(e.policy == tp.REPLICATE for e in islands))
        self.assertTrue(all(e.local_shape == e.global_shape for e in islands))

    def test_shards_cover_every_axis_exactly_once(self):
        for entry in self.tp8.entries:
            if not entry.sharded:
                continue
            axis = entry.axis if entry.axis is not None else 0
            covered = [0] * entry.global_shape[axis]
            if entry.segments:
                for segment in entry.segments:
                    for index in range(segment.src_start, segment.src_stop):
                        covered[index] += 1
                # two ranges per rank: value chunk and gate chunk, one each
                self.assertEqual(sum(covered), 2 * entry.global_shape[axis] // 2)
            else:
                length = entry.local_shape[axis]
                for rank in range(self.tp8.world_size):
                    for index in range(rank * length, (rank + 1) * length):
                        covered[index] += 1
            self.assertTrue(all(count == 1 for count in covered), entry.name)

    def test_lowrank_runtime_shapes_use_rank_64_padding(self):
        padded = [e for e in self.tp8.entries if e.padded_rank is not None]
        self.assertGreater(len(padded), 0)
        self.assertTrue(any(e.padded_rank > e.checkpoint_rank for e in padded))
        for entry in padded:
            self.assertEqual(entry.padded_rank % 64, 0)
            self.assertEqual(entry.padded_rank,
                             math.ceil(entry.checkpoint_rank / 64) * 64)
            if entry.policy == tp.ROWWISE:  # down: (rank, in) -> (pad, in/ws)
                self.assertEqual(entry.runtime_local_shape[0], entry.padded_rank)
                self.assertEqual(entry.runtime_local_shape[1],
                                 entry.global_shape[1] // 8)
                self.assertEqual(len(entry.local_shape), 2)
            else:  # up: (out, rank) -> (out/ws, pad)
                self.assertEqual(entry.runtime_local_shape[1], entry.padded_rank)
                self.assertEqual(entry.runtime_local_shape[0],
                                 entry.global_shape[0] // 8)

    def test_tp_sizes_shrink_per_rank_monotonically(self):
        sizes = [tp.build_plan(size).bytes_report()["mib_per_rank"] for size in (1, 2, 4, 8)]
        self.assertEqual(sizes, sorted(sizes, reverse=True))
        self.assertGreater(sizes[0], sizes[1])

    def test_fail_closed_on_unknown_block_family(self):
        with self.assertRaises(tp.ShardPlanError) as ctx:
            tp.classify("transformer_blocks.0.mystery.weight", (4, 4))
        self.assertIn("unknown", str(ctx.exception))

    def test_fail_closed_when_heads_do_not_divide(self):
        with self.assertRaises(tp.ShardPlanError) as ctx:
            tp.build_plan(16)  # inner/ffn divide 16, but 56 heads do not
        self.assertIn("heads", str(ctx.exception))

    def test_contract_cross_check_reports_the_contracts_undercount(self):
        cross = tp.contract_cross_check(8)
        self.assertTrue(cross["independent_match"])
        self.assertFalse(cross["contract_match"])
        self.assertEqual(cross["independent_recompute_bytes_per_rank"],
                         cross["plan_checkpoint_layout_bytes_per_rank"])
        self.assertEqual(
            cross["plan_checkpoint_layout_bytes_per_rank"]
            - cross["contract_bytes_per_rank"], 303407104
        )
        self.assertIn("continue", cross["note"])


class BoundaryTests(unittest.TestCase):
    def test_boundary_fits_and_fails_closed(self):
        plan = tp.build_plan(8)
        bound = plan.resident_bound()
        self.assertEqual(bound["weights_mib"], 4640)
        self.assertEqual(bound["required_mib"], 4640 + 64 + 512)
        self.assertFalse(bound["cpu_weight_offload"])
        fitted = plan.assert_fit(32768)
        self.assertTrue(fitted["fits"])
        with self.assertRaises(tp.ShardPlanError):
            plan.assert_fit(1000)

    def test_report_is_json_serialisable_and_keeps_the_receipt(self):
        report = tp.plan_report(8)
        payload = json.dumps(report)
        decoded = json.loads(payload)
        self.assertEqual(decoded["r321_divergence"]["first_divergence"]["differing_elements"], 18)
        self.assertEqual(decoded["r321_divergence"]["final"]["video_max_abs"], 1.318)
        self.assertEqual(decoded["tp1_mib"], 26162)
        self.assertTrue(decoded["validation"]["ok"])


class DivergenceTests(unittest.TestCase):
    def test_compare_reports_first_divergence_and_count(self):
        reference = np.array([1.0, 2.0, 3.0, 4.0])
        candidate = np.array([1.0, 2.5, 3.0, 4.0])
        divergence = tp.compare_tensors(reference, candidate)
        self.assertEqual(divergence.count, 1)
        self.assertEqual(divergence.first_index, 1)
        self.assertAlmostEqual(divergence.max_abs, 0.5)
        self.assertFalse(divergence.identical)
        same = tp.compare_tensors(reference, reference)
        self.assertTrue(same.identical)
        self.assertEqual(same.count, 0)
        self.assertIsNone(same.first_index)

    def test_non_finite_is_reported_not_hidden(self):
        divergence = tp.compare_tensors(np.array([1.0, np.nan]), np.array([1.0, 2.0]))
        self.assertFalse(divergence.identical)
        self.assertEqual(divergence.first_index, 1)
        self.assertEqual(divergence.max_abs, math.inf)

    def test_envelope_tracks_the_worst_layer(self):
        envelope = tp.DivergenceEnvelope()
        envelope.add("early", np.zeros(4), np.full(4, 1e-4))
        envelope.add("late", np.zeros(4), np.full(4, 1.3))
        summary = envelope.as_dict()
        self.assertEqual(summary["worst_layer"], "late")
        self.assertEqual(summary["worst_max_abs"], 1.3)
        self.assertEqual(summary["worst_differing_elements"], 4)

    def test_r321_receipt_is_preserved_verbatim(self):
        receipt = tp.R321_DIVERGENCE
        self.assertEqual(receipt["first_divergence"]["tensor"], "context_embedder")
        self.assertEqual(receipt["first_divergence"]["differing_elements"], 18)
        self.assertEqual(receipt["first_divergence"]["numel"], 344064)
        self.assertEqual(receipt["first_divergence"]["max_abs"], 2.44e-4)
        self.assertEqual(receipt["final"], {"video_max_abs": 1.318, "audio_max_abs": 0.0763})
        self.assertIn("bit-identical", receipt["repeated_linear"])
        json.dumps(receipt)


class ExecutableLayerTests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(20261201)

    def _weight(self, *shape: int) -> np.ndarray:
        return self.rng.normal(0.0, 0.2, size=shape)

    def test_replicated_linear_is_dense_and_communicates_nothing(self):
        weight = self._weight(16, 8)
        x = self._weight(3, 8)
        fake = tp.FakeTP(1)
        got = tp.sharded_linear(weight, x, tp.REPLICATE, fake)
        np.testing.assert_allclose(got, x @ weight.T, atol=1e-12)
        self.assertEqual(fake.bytes_moved, 0)

    def test_colwise_linear_matches_dense(self):
        weight = self._weight(32, 8)
        x = self._weight(3, 8)
        for world_size in (2, 4):
            fake = tp.FakeTP(world_size)
            got = tp.sharded_linear(weight, x, tp.COLWISE, fake)
            np.testing.assert_allclose(got, x @ weight.T, atol=1e-12)
            self.assertEqual(fake.calls["all_gather"], 1)

    def test_rowwise_linear_matches_dense_and_all_reduces(self):
        weight = self._weight(8, 32)
        x = self._weight(3, 32)
        for world_size in (2, 4):
            fake = tp.FakeTP(world_size)
            got = tp.sharded_linear(weight, x, tp.ROWWISE, fake)
            np.testing.assert_allclose(got, x @ weight.T, atol=1e-12)
            self.assertEqual(fake.calls["all_reduce"], 1)

    def test_rowwise_split_input_adaln_matches_dense(self):
        weight = self._weight(48, 4)
        bias = self.rng.normal(0.0, 0.05, size=48)
        temb = self._weight(2, 4)
        for world_size in (2, 4):
            fake = tp.FakeTP(world_size)
            got = tp.sharded_adaln(weight, temb, fake, bias=bias)
            np.testing.assert_allclose(got, temb @ weight.T + bias, atol=1e-12)

    def test_packed_swiglu_ffn_matches_dense(self):
        hidden, ffn = 8, 16
        proj = self._weight(2 * ffn, hidden)
        down = self._weight(hidden, ffn)
        x = self._weight(3, hidden)
        local = x @ proj.T
        value, gate = np.split(local, 2, axis=-1)
        dense = (value * tp.silu(gate)) @ down.T
        for world_size in (2, 4, 8):
            fake = tp.FakeTP(world_size)
            got = tp.sharded_swiglu_ffn(proj, down, x, fake)
            np.testing.assert_allclose(got, dense, atol=1e-12)
            # it must not need an all-gather in the middle
            self.assertEqual(fake.calls["all_gather"], 0)
            self.assertEqual(fake.calls["all_reduce"], 1)

    def test_lowrank_up_down_matches_dense(self):
        down = self._weight(6, 8)
        up = self._weight(12, 6)
        x = self._weight(3, 8)
        dense = (x @ down.T) @ up.T
        for world_size in (2, 4):
            fake = tp.FakeTP(world_size)
            got = tp.sharded_lowrank(down, up, x, fake)
            np.testing.assert_allclose(got, dense, atol=1e-12)
            self.assertEqual(fake.calls["all_reduce"], 1)
            self.assertEqual(fake.calls["all_gather"], 1)

    def test_head_sharded_attention_with_rope_matches_dense(self):
        heads, head_dim, hidden, seq = 8, 12, 16, 5  # rope rotary dim = 2*3*2 = 12
        qkv = self._weight(3 * heads * head_dim, hidden)
        out = self._weight(hidden, heads * head_dim)
        x = self._weight(seq, hidden)
        positions = np.stack([np.zeros(seq), np.arange(seq), np.zeros(seq)], axis=-1)
        cos, sin = tp.rope_cos_sin(positions, rope_freq_dim=2)
        dense = tp._dense_attention(qkv, out, x, cos, sin, heads, head_dim)
        for world_size in (2, 4):
            fake = tp.FakeTP(world_size)
            got = tp.sharded_attention(qkv, out, x, cos, sin, fake,
                                       heads=heads, head_dim=head_dim)
            np.testing.assert_allclose(got, dense, atol=1e-12)
            self.assertEqual(fake.calls["all_reduce"], 1)

    def test_full_block_matches_dense(self):
        block = tp.DenseBlock.random(7, hidden=16, heads=4, head_dim=12, ffn=32,
                                     time_embed_dim=4, modality=1)
        hidden_states = self._weight(5, block.hidden)
        temb = self._weight(1, block.time_embed_dim)
        positions = np.stack([np.zeros(5), np.arange(5), np.zeros(5)], axis=-1)
        cos, sin = tp.rope_cos_sin(positions, rope_freq_dim=2)
        dense = block.forward(hidden_states, temb, cos, sin)
        for world_size in (1, 2, 4):
            fake = tp.FakeTP(world_size)
            got = tp.sharded_block(block, hidden_states, temb, cos, sin, fake)
            np.testing.assert_allclose(got, dense, atol=1e-11,
                                       err_msg=f"TP{world_size}")
            if world_size > 1:
                self.assertGreater(fake.bytes_moved, 0)

    def test_fp16_quantised_weights_give_an_envelope_not_bitwise_parity(self):
        """TP arithmetic itself is near-exact; device FP16 GEMM order is the R321 driver."""
        block = tp.DenseBlock.random(11, hidden=16, heads=4, head_dim=12, ffn=32,
                                     time_embed_dim=4, modality=1)
        for name in ("norm1", "norm2", "qkv", "out", "proj", "down", "adaln", "adaln_bias"):
            setattr(block, name, getattr(block, name).astype(np.float16).astype(np.float64))
        hidden_states = self._weight(5, block.hidden).astype(np.float16).astype(np.float64)
        temb = self._weight(1, block.time_embed_dim).astype(np.float16).astype(np.float64)
        positions = np.stack([np.zeros(5), np.arange(5), np.zeros(5)], axis=-1)
        cos, sin = tp.rope_cos_sin(positions, rope_freq_dim=2)
        reference = block.forward(hidden_states, temb, cos, sin)
        envelope = tp.DivergenceEnvelope()
        for world_size in (2, 4):  # time_embed_dim=4 bounds the prototype TP degree
            fake = tp.FakeTP(world_size)
            candidate = tp.sharded_block(block, hidden_states, temb, cos, sin, fake)
            envelope.add(f"block_tp{world_size}", reference, candidate)
        summary = envelope.as_dict()
        self.assertLessEqual(summary["worst_max_abs"], 1e-12)


class RoundTripTests(unittest.TestCase):
    def test_tiny_checkpoint_roundtrip_is_bit_exact(self):
        arch = tiny_arch(lowrank=(("transformer_blocks.1.ff.net.0.proj", 4),
                                 ("transformer_blocks.1.attn.to_q", 3)))
        plan = tp.build_plan(2, arch=arch)
        self.assertTrue(plan.validate()["ok"])
        dense = {}
        rng = np.random.default_rng(3)
        for name, contract in tp.expected_state_dict(arch).items():
            shape = tuple(contract.shape)
            if contract.role == "FP32":
                dense[name] = rng.normal(size=shape).astype(np.float32)
            else:
                values = rng.normal(size=shape).astype(np.float16)
                dense[name] = values
        shards = tp.partition_state_dict(dense, plan)
        assembled = tp.assemble_state_dict(shards, plan)
        self.assertEqual(set(assembled), set(dense))
        for name, expected in dense.items():
            self.assertTrue(np.array_equal(assembled[name], expected), name)

    def test_padded_rank_is_zero_filled_and_reconstructed(self):
        arch = tiny_arch(lowrank=(("transformer_blocks.1.attn.to_q", 3),
                                 ("transformer_blocks.1.ff.net.2", 5)))
        plan = tp.build_plan(2, arch=arch)
        dense = {name: np.ones(tuple(c.shape), dtype=np.float16)
                 for name, c in tp.expected_state_dict(arch).items()}
        shards = tp.partition_state_dict(dense, plan)
        assembled = tp.assemble_state_dict(shards, plan)
        padded = [e for e in plan.entries if e.padded_rank is not None]
        self.assertGreater(len(padded), 0)
        for entry in padded:
            for rank in range(plan.world_size):
                local = shards[rank][entry.name]
                self.assertEqual(tuple(local.shape), entry.runtime_local_shape)
                if entry.policy == tp.ROWWISE:  # down: pad rows are zero
                    self.assertTrue(np.all(local[entry.checkpoint_rank:] == 0))
                    self.assertTrue(np.all(local[: entry.checkpoint_rank] == 1))
                else:  # up: pad cols are zero
                    self.assertTrue(np.all(local[:, entry.checkpoint_rank:] == 0))
                    self.assertTrue(np.all(local[:, : entry.checkpoint_rank] == 1))
        for name, expected in dense.items():
            self.assertTrue(np.array_equal(assembled[name], expected), name)

    def test_selected_real_entries_roundtrip_exactly(self):
        plan = tp.build_plan(8)
        wanted = {
            "transformer_blocks.0.attn.to_q.weight",
            "transformer_blocks.0.attn.to_out.0.weight",
            "transformer_blocks.0.ff.net.0.proj.weight",
            "transformer_blocks.1.attn.to_q.down.weight",
            "transformer_blocks.1.attn.to_q.up.weight",
            "proj_out.weight",
            "transformer_blocks.0.norm1.weight",
        }
        entries = [entry for entry in plan.entries if entry.name in wanted]
        self.assertEqual(len(entries), len(wanted))
        subset = tp.ShardPlan(world_size=8, entries=tuple(entries), arch=PINNED_ARCH)
        # Integer-origin finite patterns exercise large output offsets without
        # float16 arange overflowing into an uninformative tail of infinities.
        dense = {}
        for entry in entries:
            payload = np.empty(entry.global_shape, dtype=np.float32 if entry.element_bytes == 4 else np.float16)
            flat = payload.reshape(-1)
            for start in range(0, flat.size, 1 << 20):
                stop = min(flat.size, start + (1 << 20))
                pattern = (np.arange(start, stop, dtype=np.uint32) ^ (start >> 20)) & 2047
                flat[start:stop] = pattern
            dense[entry.name] = payload
        shards = tp.partition_state_dict(dense, subset)
        assembled = tp.assemble_state_dict(shards, subset)
        for name, expected in dense.items():
            self.assertTrue(np.array_equal(assembled[name], expected), name)


class CliTests(unittest.TestCase):
    def test_cli_summary_and_json(self):
        self.assertEqual(tp.main(["--all"]), 0)
        self.assertEqual(tp.main(["--world-size", "8", "--json"]), 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)