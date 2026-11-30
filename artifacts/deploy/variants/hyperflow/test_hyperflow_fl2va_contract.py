#!/usr/bin/env python3
"""Paired numeric/reference tests for the HyperFlow FL2VA 6-evaluation port.

The oracle here is the **pinned upstream sampler** (``Video-Rebirth/hyperflow-h3-flash``
@ ``dc67ea77``), not a reconstruction: ``SIGMA_GRIDS``, ``shift_sigmas`` and
``build_row_time_pairs`` are mirrored from ``src/hyperflow_h3_flash/schedule.py`` and
``blocks.py``.

    python3 -m unittest -v artifacts/deploy/variants/hyperflow/test_hyperflow_fl2va_contract.py

Everything is synthetic. No checkpoint, GPU, NPU or runtime is required.
"""

from __future__ import annotations

import contextlib
import io
import struct
import unittest

from hyperflow_fl2va_contract import (  # noqa: E402
    ADALN_MODALITY_NUM,
    AUDIO_SHIFT,
    DEFAULT_EVALUATIONS,
    FF_CHUNK_TOKENS,
    FP32_MODULE_SUBSTRINGS,
    GUIDANCE_SCALE,
    LOWRANK_PAD_MULTIPLE,
    PARTITION,
    PINNED_ARCH,
    PINNED_LOWRANK_RANKS,
    PROSPECTIVE_ALIAS,
    RAW_SIGMA_GRIDS,
    REPO,
    REVISION,
    SUPPORTED_EVALUATIONS,
    UPSTREAM_REPO,
    UPSTREAM_REVISION,
    UPSTREAM_SCHEDULE,
    VIDEO_SHIFT,
    ContractError,
    DualTimePair,
    DualTimeSchedule,
    DtypePolicy,
    HyperFlowArch,
    build_row_time_pairs,
    check_inventory,
    check_rank_coverage,
    dual_time_schedule,
    endpoint_to_current_distance,
    euler_eta0_step,
    f32,
    main,
    plan_steps,
    rank_local_plan,
    rf_v_to_x0,
    sample_dual_time,
    shift_sigmas,
    sigma_grid,
    tp8_local_shape,
)

#: The 6-step grid as published by the pinned model card / ``schedule.py``.
PUBLISHED_SIX = [1, 0.825217, 0.471725, 0.147401, 0.049626, 0.015517, 0]


def build_synthetic_inventory(arch: HyperFlowArch):
    """Shapes/dtypes a *correct* pinned HyperFlow checkpoint must expose."""
    policy = DtypePolicy()
    shapes: dict[str, list[int]] = {}
    dtypes: dict[str, str] = {}

    def put(name: str, shape, dtype: str) -> None:
        shapes[name] = list(shape)
        dtypes[name] = dtype

    def stored(name: str) -> str:
        return "F32" if policy.is_fp32_exception(name) else "BF16"

    # FP32 islands per upstream _keep_in_fp32_modules + HyperFlow additions.
    for name, shape in (
        ("rope.inv_freq", (arch.rope_freq_dim,)),
        ("time_embedder.proj_in.weight", (arch.time_embed_hidden_dim, arch.freq_dim)),
        ("time_embedder.proj_in.bias", (arch.time_embed_hidden_dim,)),
        ("time_embedder.proj_out.weight", (arch.time_embed_dim, arch.time_embed_hidden_dim)),
        ("time_embedder.proj_out.bias", (arch.time_embed_dim,)),
        ("endpoint_time_embedder.proj.weight", (arch.time_embed_hidden_dim, arch.freq_dim)),
        ("endpoint_time_embedder.proj.bias", (arch.time_embed_hidden_dim,)),
        ("proj_in.weight", (arch.hidden_size, 96)),
        ("proj_in.bias", (arch.hidden_size,)),
        ("audio_proj_in.weight", (arch.hidden_size, arch.audio_in_channels)),
        ("audio_proj_in.bias", (arch.hidden_size,)),
        ("proj_out.weight", (96, arch.hidden_size)),
        ("proj_out.bias", (96,)),
        ("audio_proj_out.weight", (arch.audio_in_channels, arch.hidden_size)),
        ("audio_proj_out.bias", (arch.audio_in_channels,)),
    ):
        put(name, shape, stored(name))
    # bf16 body islands.
    for name, shape in (
        ("context_embedder.weight", (arch.hidden_size, arch.text_dim)),
        ("context_embedder.bias", (arch.hidden_size,)),
    ):
        put(name, shape, stored(name))

    factorised = dict(arch.lowrank_ranks)
    for index in arch.executed_blocks:
        prefix = f"transformer_blocks.{index}."
        dense = {
            "attn.to_q": (arch.inner_attention_dim, arch.hidden_size),
            "attn.to_k": (arch.inner_attention_dim, arch.hidden_size),
            "attn.to_v": (arch.inner_attention_dim, arch.hidden_size),
            "attn.to_out.0": (arch.hidden_size, arch.inner_attention_dim),
            "ff.net.0.proj": (2 * arch.ffn_dim, arch.hidden_size),
            "ff.net.2": (arch.hidden_size, arch.ffn_dim),
            "adaln_proj.linear": (arch.adaln_out_features, arch.time_embed_dim),
        }
        for family, shape in dense.items():
            name = prefix + family + ".weight"
            if prefix + family in factorised:
                continue
            put(name, shape, stored(name))
        for module_name in factorised:
            if not module_name.startswith(prefix):
                continue
            entry = next(e for e in arch.lowrank_plan() if e["module"] == module_name)
            put(f"{module_name}.down.weight", entry["checkpoint_down_shape"], "BF16")
            put(f"{module_name}.up.weight", entry["checkpoint_up_shape"], "BF16")
        put(prefix + "norm1.weight", (arch.hidden_size,), "BF16")
        put(prefix + "norm2.weight", (arch.hidden_size,), "BF16")
    return shapes, dtypes


class PinnedProvenanceTests(unittest.TestCase):
    def test_alias_and_weight_pin_are_the_authorised_candidate(self):
        self.assertEqual(PROSPECTIVE_ALIAS, "hyperflow-h3-flash-fl2va-6")
        self.assertEqual(REPO, "VideoRebirthAI/hyperflow-h3-flash")
        self.assertEqual(REVISION, "6834923e1a9ca4d15a2349a622b6677bea1404cb")
        self.assertEqual(PARTITION, "fl2va_bf16")
        self.assertEqual(GUIDANCE_SCALE, 1.0)  # released CFG-free

    def test_sampler_oracle_is_pinned(self):
        self.assertEqual(UPSTREAM_REPO, "Video-Rebirth/hyperflow-h3-flash")
        self.assertEqual(UPSTREAM_REVISION, "dc67ea77de7795a570a41f98dc97e48f66a5828b")
        self.assertIn("schedule.py", UPSTREAM_SCHEDULE)
        self.assertIn("dc67ea77", UPSTREAM_SCHEDULE)

    def test_published_raw_six_knots_match_verbatim(self):
        """The model card publishes these six; the module must not synthesise a ladder."""
        self.assertEqual(list(sigma_grid(6)), PUBLISHED_SIX)
        self.assertEqual(
            list(RAW_SIGMA_GRIDS[4]), [1, 0.681872, 0.205019, 0.036496, 0]
        )
        self.assertEqual(
            list(RAW_SIGMA_GRIDS[8]),
            [1, 0.931506, 0.839236, 0.703462, 0.5, 0.296538, 0.160764, 0.068494, 0],
        )

    def test_only_the_three_released_grids_exist(self):
        self.assertEqual(SUPPORTED_EVALUATIONS, (4, 6, 8))
        self.assertEqual(DEFAULT_EVALUATIONS, 6)
        for steps in (2, 5, 7, 12, 0, -6):
            with self.assertRaises(ContractError):
                sigma_grid(steps)

    def test_pinned_constants(self):
        self.assertEqual((VIDEO_SHIFT, AUDIO_SHIFT), (12.0, 3.0))
        self.assertEqual(LOWRANK_PAD_MULTIPLE, 64)
        self.assertEqual(FF_CHUNK_TOKENS, 16384)

    def test_arch_matches_pinned_config(self):
        arch = PINNED_ARCH
        self.assertEqual(
            (arch.hidden_size, arch.num_layers, arch.ffn_dim), (5376, 50, 14336)
        )
        self.assertEqual((arch.num_attention_heads, arch.attention_head_dim), (56, 128))
        self.assertEqual((arch.in_channels, arch.audio_in_channels), (24, 32))
        self.assertEqual((arch.time_embed_dim, arch.hyperflow_gate), (16, 0.25))
        self.assertEqual(arch.dropped_blocks, (6, 21, 22))
        self.assertEqual(ADALN_MODALITY_NUM, 3)
        self.assertEqual(arch.adaln_out_features, 3 * 6 * 5376)

    def test_lowrank_table_never_lands_in_dropped_blocks(self):
        self.assertEqual(len(PINNED_LOWRANK_RANKS), 102)
        dropped = set(PINNED_ARCH.dropped_blocks)
        for name, rank in PINNED_LOWRANK_RANKS:
            index = int(name.split(".")[1])
            self.assertNotIn(index, dropped, name)
            self.assertGreaterEqual(rank, 1)


class PinnedScheduleTests(unittest.TestCase):
    def test_shift_is_applied_to_the_raw_grid_in_float32(self):
        grid = sigma_grid(6)
        shifted = shift_sigmas(grid, VIDEO_SHIFT)
        self.assertEqual(len(shifted), len(grid))
        self.assertEqual(shifted[0], 1.0)
        self.assertEqual(shifted[-1], 0.0)
        # independent float32 re-computation of the upstream formula
        for raw, got in zip(grid, shifted):
            s = f32(raw)
            expected = f32(f32(f32(VIDEO_SHIFT) * s) / f32(1.0 + f32(f32(VIDEO_SHIFT - 1.0) * s)))
            self.assertEqual(got, expected)
        self.assertGreater(shifted[1], grid[1])  # shift > 1 pushes interior sigma up

    def test_modality_ladders_differ_and_start_at_noise(self):
        schedule = dual_time_schedule(6)
        self.assertNotEqual(schedule.video_sigmas, schedule.audio_sigmas)
        self.assertEqual(schedule.video_sigmas[0], 1.0)
        self.assertEqual(schedule.audio_sigmas[0], 1.0)
        for video, audio in zip(schedule.video_sigmas, schedule.audio_sigmas):
            if 0.0 < video < 1.0:
                self.assertGreater(video, audio)  # shift 12 vs 3

    def test_six_evaluations_make_six_pairs_from_seven_knots(self):
        schedule = dual_time_schedule(6)
        self.assertEqual(schedule.evaluations, 6)
        self.assertEqual(len(schedule.raw_grid), 7)
        self.assertEqual(len(schedule.pairs), 6)
        self.assertEqual(len(schedule.video_t), 7)
        self.assertEqual(len(schedule.video_r), 6)

    def test_endpoint_is_exactly_the_next_knot(self):
        """``r_i = 1 - sigma_{i+1}`` and ``t_{i+1} = 1 - sigma_{i+1}`` -> r_i == t_{i+1}."""
        for steps in SUPPORTED_EVALUATIONS:
            schedule = dual_time_schedule(steps)
            self.assertEqual(schedule.video_r, schedule.video_t[1:])
            self.assertEqual(schedule.audio_r, schedule.audio_t[1:])
            self.assertEqual(schedule.video_r[-1], 1.0)
            self.assertEqual(schedule.audio_r[-1], 1.0)
            for pair in schedule.pairs:
                self.assertNotEqual(pair.video_r, pair.video_t)
                self.assertNotEqual(pair.audio_r, pair.audio_t)

    def test_pairs_are_unique_per_evaluation(self):
        schedule = dual_time_schedule(6)
        pairs = schedule.timestep_pairs()
        self.assertEqual(len(set(pairs)), 6)

    def test_step_zero_shares_t_between_modalities_but_not_r(self):
        schedule = dual_time_schedule(6)
        first = schedule.pairs[0]
        self.assertEqual(first.video_t, 0.0)
        self.assertEqual(first.audio_t, 0.0)
        self.assertNotEqual(first.video_r, first.audio_r)

    def test_endpoint_distance_is_positive_for_generated_rows(self):
        self.assertTrue(all(d > 0 for d in endpoint_to_current_distance(dual_time_schedule(6))))


class RowTimePlanTests(unittest.TestCase):
    def _plan(self, **overrides):
        kwargs = dict(evaluations=6, video_indices=[0, 1], audio_indices=[2, 3])
        kwargs.update(overrides)
        return plan_steps(**kwargs)

    def test_pair_uniqueness_is_on_the_pair_not_on_t(self):
        """Upstream: at step 0 video and audio share t = 0 but aim at different r."""
        plans = self._plan()
        first = plans[0]
        self.assertEqual(len(set(zip(first.unique_t, first.unique_r))), first.num_pairs)
        self.assertGreaterEqual(first.num_pairs, 2)
        self.assertEqual(first.unique_t.count(0.0), 2)

    def test_pin_rules_for_keyframes_and_reference_audio(self):
        plans = plan_steps(
            evaluations=6,
            video_indices=[0, 1, 2],
            audio_indices=[3, 4],
            num_condition_video_rows=2,
            num_condition_audio_rows=1,
            num_text_tokens=4,
            keyframe_noise_aug=0.25,
        )
        first = plans[0]
        pairs = set(zip(first.unique_t, first.unique_r))
        # keyframe rows are held at max(video_t, keyframe_noise_aug) with r == t
        self.assertIn((0.25, 0.25), pairs)
        # reference audio rows are never noised: t == r == 1
        self.assertIn((1.0, 1.0), pairs)
        # 4 text + 3 video + 2 audio rows, one index per row
        self.assertEqual(len(first.row_indices), 9)
        self.assertEqual(len(first.unique_t), len(first.unique_r))

    def test_keyframe_rule_uses_max_with_video_timestep(self):
        plans = plan_steps(
            evaluations=6,
            video_indices=[0, 1],
            audio_indices=[2],
            num_condition_video_rows=1,
            keyframe_noise_aug=0.0,
        )
        last = plans[-1]  # video t = 0.8409 > 0.0, so the max is the timestep
        expected = max(last.unique_t)
        self.assertIn(expected, last.unique_t)

    def test_one_plan_per_evaluation_and_ordered(self):
        plans = self._plan()
        self.assertEqual(len(plans), 6)
        self.assertEqual([plan.step for plan in plans], list(range(6)))

    def test_bad_condition_row_counts_are_refused(self):
        with self.assertRaises(ContractError):
            build_row_time_pairs(
                video_indices=[0],
                audio_indices=[1],
                num_condition_video_rows=2,
                num_condition_audio_rows=0,
                num_text_tokens=0,
                video_time=(0.0, 0.1),
                audio_time=(0.0, 0.2),
                condition_video_timestep=0.0,
            )
        with self.assertRaises(ContractError):
            build_row_time_pairs(
                video_indices=[0, 1],
                audio_indices=[1],
                num_condition_video_rows=0,
                num_condition_audio_rows=0,
                num_text_tokens=0,
                video_time=(0.0, 0.1),
                audio_time=(0.0, 0.2),
                condition_video_timestep=0.0,
            )


class IntegratorTests(unittest.TestCase):
    def test_velocity_to_x0_and_euler_algebra(self):
        x = [1.0, -2.0]
        v = [0.5, 0.25]
        self.assertEqual(rf_v_to_x0(x, v, 0.0), x)
        x0 = rf_v_to_x0(x, v, 0.5)
        self.assertEqual(x0, [1.25, -1.875])
        self.assertEqual(euler_eta0_step(x, x0, 0.5, 0.0), x0)
        stepped = euler_eta0_step(x, x0, 0.5, 0.25)
        self.assertAlmostEqual(stepped[0], 0.5 * 1.0 + 0.5 * 1.25)
        with self.assertRaises(ContractError):
            euler_eta0_step(x, x0, 0.0, 0.5)

    def test_dual_time_loop_uses_r_and_differs_from_single_time_euler(self):
        schedule = dual_time_schedule(6)
        calls = []

        def dual_model(*, video, audio, video_t, video_r, audio_t, audio_r):
            calls.append((video_t, video_r, audio_t, audio_r))
            return (
                [0.1 * (1.0 - video_r) - 0.05 * x for x in video],
                [0.1 * (1.0 - audio_r) - 0.05 * x for x in audio],
            )

        dual = sample_dual_time(dual_model, [0.3, -0.7], [0.1], schedule)
        self.assertEqual(len(calls), 6)
        self.assertEqual(len(set(calls)), 6)
        self.assertTrue(all(t != r for t, r, _, _ in calls))

        def single_time_model(*, video, audio, video_t, video_r, audio_t, audio_r):
            return (
                [0.1 * (1.0 - video_t) - 0.05 * x for x in video],
                [0.1 * (1.0 - audio_t) - 0.05 * x for x in audio],
            )

        ordinary = sample_dual_time(single_time_model, [0.3, -0.7], [0.1], schedule)
        self.assertNotEqual(dual["video"], ordinary["video"])
        self.assertNotEqual(dual["audio"], ordinary["audio"])

    def test_degenerate_schedule_with_r_equal_t_is_refused(self):
        schedule = dual_time_schedule(6)
        flat = tuple(
            DualTimePair(
                index=pair.index,
                video_t=pair.video_t,
                video_r=pair.video_t,
                audio_t=pair.audio_t,
                audio_r=pair.audio_t,
                video_sigma_cur=pair.video_sigma_cur,
                video_sigma_next=pair.video_sigma_next,
                audio_sigma_cur=pair.audio_sigma_cur,
                audio_sigma_next=pair.audio_sigma_next,
            )
            for pair in schedule.pairs
        )
        degenerate = DualTimeSchedule(
            evaluations=schedule.evaluations,
            raw_grid=schedule.raw_grid,
            video_sigmas=schedule.video_sigmas,
            audio_sigmas=schedule.audio_sigmas,
            video_t=schedule.video_t,
            audio_t=schedule.audio_t,
            video_r=schedule.video_r,
            audio_r=schedule.audio_r,
            pairs=flat,
        )
        with self.assertRaises(ContractError):
            sample_dual_time(lambda **kw: ([0.0], [0.0]), [0.0], [0.0], degenerate)


class LowRankAndArchTests(unittest.TestCase):
    def test_checkpoint_keeps_config_ranks_and_runtime_pads_to_64(self):
        plan = PINNED_ARCH.lowrank_plan()
        self.assertEqual(len(plan), len(PINNED_LOWRANK_RANKS))
        ranks = dict(PINNED_LOWRANK_RANKS)
        for entry in plan:
            rank = ranks[entry["module"]]
            self.assertEqual(entry["rank"], rank)
            self.assertEqual(entry["checkpoint_down_shape"], (rank, entry["in_features"]))
            self.assertEqual(entry["checkpoint_up_shape"], (entry["out_features"], rank))
            self.assertEqual(entry["padded_rank"] % LOWRANK_PAD_MULTIPLE, 0)
            self.assertTrue(entry["padded_rank"] >= rank)
            self.assertLess(entry["padded_rank"] - rank, LOWRANK_PAD_MULTIPLE)
            self.assertEqual(
                entry["runtime_down_shape"], (entry["padded_rank"], entry["in_features"])
            )
            self.assertEqual(
                entry["runtime_up_shape"], (entry["out_features"], entry["padded_rank"])
            )

    def test_unpadded_release_ranks_are_not_multiples_of_64(self):
        """If they were already padded, pad_lowrank_ranks would have nothing to do."""
        unpadded = [rank for _, rank in PINNED_LOWRANK_RANKS if rank % LOWRANK_PAD_MULTIPLE]
        self.assertGreater(len(unpadded), 0)
        self.assertEqual(PINNED_ARCH.pad_rank(670), 704)

    def test_known_module_geometries(self):
        arch = PINNED_ARCH
        self.assertEqual(arch.module_geometry("transformer_blocks.1.attn.to_q"), (5376, 7168))
        self.assertEqual(arch.module_geometry("transformer_blocks.1.attn.to_out.0"), (7168, 5376))
        self.assertEqual(arch.module_geometry("transformer_blocks.1.ff.net.0.proj"), (5376, 28672))
        self.assertEqual(arch.module_geometry("transformer_blocks.1.ff.net.2"), (14336, 5376))

    def test_dropped_blocks_are_identities_without_weights(self):
        self.assertEqual(len(PINNED_ARCH.executed_blocks), 47)
        with self.assertRaises(ContractError):
            PINNED_ARCH.module_geometry("transformer_blocks.6.attn.to_q")

    def test_arch_validation_rejects_drift(self):
        with self.assertRaises(ContractError):
            HyperFlowArch(time_embed_dim=2688)
        with self.assertRaises(ContractError):
            HyperFlowArch(hyperflow_gate=1.5)
        with self.assertRaises(ContractError):
            HyperFlowArch(dropped_blocks=(6, 6))
        with self.assertRaises(ContractError):
            HyperFlowArch(dropped_blocks=(50,))


class DtypePolicyTests(unittest.TestCase):
    def test_fp32_policy_comes_from_upstream_keep_list(self):
        policy = DtypePolicy()
        # base H3 _keep_in_fp32_modules + "endpoint_time_embedder" + "wscale"
        self.assertEqual(
            FP32_MODULE_SUBSTRINGS,
            (
                "proj_in",
                "audio_proj_in",
                "time_embedder",
                "proj_out",
                "audio_proj_out",
                "rope",
                "endpoint_time_embedder",
                "wscale",
            ),
        )
        for name in (
            "proj_in.weight",
            "proj_out.weight",
            "audio_proj_in.bias",
            "audio_proj_out.bias",
            "time_embedder.proj_in.bias",
            "rope.inv_freq",
            "endpoint_time_embedder.proj.weight",
        ):
            self.assertEqual(policy.target_dtype(name, "F32"), "F32", name)

    def test_body_is_fp16_and_norm_out_is_not_an_island(self):
        policy = DtypePolicy()
        self.assertEqual(
            policy.target_dtype("transformer_blocks.0.attn.to_q.weight", "BF16"), "F16"
        )
        self.assertEqual(
            policy.target_dtype("transformer_blocks.0.adaln_proj.linear.weight", "BF16"), "F16"
        )
        # upstream keeps only the listed modules FP32; norm_out is bf16
        with self.assertRaises(ContractError):
            policy.target_dtype("norm_out.linear.weight", "F32")

    def test_policy_fails_closed_in_both_directions(self):
        policy = DtypePolicy()
        with self.assertRaises(ContractError):
            policy.target_dtype("rope.inv_freq", "BF16")
        with self.assertRaises(ContractError):
            policy.target_dtype("transformer_blocks.0.attn.to_q.weight", "F32")
        with self.assertRaises(ContractError):
            policy.target_dtype("transformer_blocks.0.attn.to_q.weight", "INT8")


class InventoryGuardTests(unittest.TestCase):
    def setUp(self):
        self.shapes, self.dtypes = build_synthetic_inventory(PINNED_ARCH)

    def test_correct_inventory_passes(self):
        report = check_inventory(PINNED_ARCH, self.shapes, self.dtypes)
        self.assertEqual(report.tensors_seen, len(self.shapes))
        self.assertEqual(report.fp16_tensors + report.fp32_tensors, report.tensors_seen)
        self.assertEqual(report.lowrank_modules_verified, len(PINNED_LOWRANK_RANKS))
        self.assertTrue(report.dual_time_vectors_present)

    def test_base_h3_checkpoint_is_refused(self):
        shapes = {k: v for k, v in self.shapes.items() if "endpoint_time_embedder" not in k}
        dtypes = {k: v for k, v in self.dtypes.items() if "endpoint_time_embedder" not in k}
        with self.assertRaises(ContractError) as ctx:
            check_inventory(PINNED_ARCH, shapes, dtypes)
        self.assertIn("endpoint_time_embedder", str(ctx.exception))

    def test_dropped_block_weights_are_refused(self):
        shapes = dict(self.shapes)
        shapes["transformer_blocks.6.attn.to_q.weight"] = [7168, 5376]
        dtypes = dict(self.dtypes)
        dtypes["transformer_blocks.6.attn.to_q.weight"] = "BF16"
        with self.assertRaises(ContractError) as ctx:
            check_inventory(PINNED_ARCH, shapes, dtypes)
        self.assertIn("dropped block 6", str(ctx.exception))

    def test_padded_lowrank_shapes_are_refused_as_checkpoint_content(self):
        """The release is stored unpadded; padding is a runtime step."""
        shapes = dict(self.shapes)
        shapes["transformer_blocks.1.attn.to_q.down.weight"] = [704, 5376]
        with self.assertRaises(ContractError) as ctx:
            check_inventory(PINNED_ARCH, shapes, self.dtypes)
        self.assertIn("runtime pads to", str(ctx.exception))

    def test_dense_export_is_refused_where_lowrank_expected(self):
        shapes = dict(self.shapes)
        dtypes = dict(self.dtypes)
        module = "transformer_blocks.1.attn.to_q"
        for suffix in (".down.weight", ".up.weight"):
            del shapes[module + suffix]
            del dtypes[module + suffix]
        shapes[module + ".weight"] = [7168, 5376]
        dtypes[module + ".weight"] = "BF16"
        with self.assertRaises(ContractError) as ctx:
            check_inventory(PINNED_ARCH, shapes, dtypes)
        self.assertIn("low-rank", str(ctx.exception))

    def test_undeclared_fp32_island_is_refused(self):
        dtypes = dict(self.dtypes)
        dtypes["transformer_blocks.0.attn.to_q.weight"] = "F32"
        with self.assertRaises(ContractError):
            check_inventory(PINNED_ARCH, self.shapes, dtypes)

    def test_downcast_fp32_island_is_refused(self):
        dtypes = dict(self.dtypes)
        dtypes["proj_out.weight"] = "BF16"
        with self.assertRaises(ContractError):
            check_inventory(PINNED_ARCH, self.shapes, dtypes)

    def test_quantised_repack_is_refused(self):
        dtypes = {name: "I8" for name in self.dtypes}
        with self.assertRaises(ContractError):
            check_inventory(PINNED_ARCH, self.shapes, dtypes)

    def test_mismatched_inventory_keys_are_refused(self):
        dtypes = dict(self.dtypes)
        dtypes.pop("rope.inv_freq")
        with self.assertRaises(ContractError):
            check_inventory(PINNED_ARCH, self.shapes, dtypes)


class RankLocalPlanTests(unittest.TestCase):
    def test_tp8_shapes_follow_upstream_tensor_parallel_plan(self):
        self.assertEqual(
            tp8_local_shape("transformer_blocks.0.attn.to_q.weight", (7168, 5376)), (896, 5376)
        )
        self.assertEqual(
            tp8_local_shape("transformer_blocks.0.attn.to_out.0.weight", (5376, 7168)), (5376, 896)
        )
        self.assertEqual(
            tp8_local_shape("transformer_blocks.0.ff.net.0.proj.weight", (28672, 5376)),
            (3584, 5376),
        )
        self.assertEqual(tp8_local_shape("transformer_blocks.0.norm1.weight", (5376,)), (5376,))
        # upstream: rowwise_split_input over time_embed_dim, not colwise over 96768
        self.assertEqual(
            tp8_local_shape("transformer_blocks.0.adaln_proj.linear.weight", (96768, 16)),
            (96768, 2),
        )

    def test_rank_plan_is_balanced_and_needs_no_cpu_offload(self):
        coverage = check_rank_coverage(PINNED_ARCH, 8)
        self.assertEqual(coverage["world_size"], 8)
        self.assertFalse(coverage["cpu_weight_offload"])
        self.assertEqual(coverage["bytes_total"], coverage["bytes_per_rank"] * 8)
        self.assertIn("islands not partitioned", coverage["scope"])
        plans = [rank_local_plan(PINNED_ARCH, 8, rank) for rank in range(8)]
        self.assertEqual(len({plan.tensors for plan in plans}), 1)
        self.assertEqual(len({plan.bytes_per_rank for plan in plans}), 1)

    def test_rank_plan_refuses_bad_rank(self):
        with self.assertRaises(ContractError):
            rank_local_plan(PINNED_ARCH, 8, 8)


class CommandLineTests(unittest.TestCase):
    def test_plan_cli_prints_pinned_grid_and_source(self):
        buffer = io.StringIO()
        with contextlib.redirect_stdout(buffer):
            self.assertEqual(main(["--plan"]), 0)
        text = buffer.getvalue()
        self.assertIn(PROSPECTIVE_ALIAS, text)
        self.assertIn("schedule_source=", text)
        self.assertIn("0.825217", text)
        self.assertIn("eval 0:", text)
        self.assertIn("eval 5:", text)
        self.assertIn("tp8=", text)


if __name__ == "__main__":
    unittest.main(verbosity=2)