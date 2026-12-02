"""CPU regression against the actual pinned scheduler/block method bodies.

Only the public source definitions are executed. Pipeline plumbing is stubbed;
no installed Diffusers package, checkpoint, tokenizer, VAE or accelerator is used.
"""
from __future__ import annotations

import ast
import hashlib
import inspect
import json
import unittest
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock, patch

import hyperflow_cpu_trajectory as trajectory
import hyperflow_torch as ht

SOURCES = Path(__file__).with_name("upstream_sampler")
PUBLISHER = "dc67ea77de7795a570a41f98dc97e48f66a5828b"
DIFFUSERS = "d035dcd7cc7c88e0a154609b62887d50bba9fdc2"  # v0.40.0
BLOBS = {
    "schedule.py": "143ef3af2b935dcb6615ea9609d43dff4afa56c1",
    "blocks.py": "96d7bf180448c0af86e68d84d9a31664ccdab967",
    "scheduling_minimax_h3.py": "ca69ae6a2f6aae5bb68498216316a71eb07c1f7b",
    "denoise.py": "2f2ce59bfda6065f1d4ea9745be1f830415e27e4",
    "LICENSE": "d645695673349e3947e8e5ae42332d0ac3164cd7",
    "THIRD_PARTY_NOTICES.md": "23bf1c465fcf5a992d3e4d1888eff07a92d579da",
}


def checked_sources():
    manifest = json.loads((SOURCES / "PROVENANCE.json").read_text(encoding="utf-8"))["files"]
    if set(manifest) != set(BLOBS):
        raise AssertionError("sampler provenance census changed")
    verified = {}
    for name, record in manifest.items():
        expected_source = (("huggingface/diffusers", DIFFUSERS) if name in ("scheduling_minimax_h3.py", "denoise.py")
                           else ("Video-Rebirth/hyperflow-h3-flash", PUBLISHER))
        raw = (SOURCES / name).read_bytes()
        blob = hashlib.sha1(f"blob {len(raw)}\0".encode() + raw).hexdigest()
        if ((record["repo"], record["revision"]) != expected_source or record["bytes"] != len(raw)
                or record["blob"] != blob or blob != BLOBS[name]
                or record["sha256"] != hashlib.sha256(raw).hexdigest()):
            raise AssertionError(f"sampler source identity drift: {name}")
        verified[name] = raw
    return verified


def load_definitions(sources, name, namespace, *, definitions, constants=()):
    """Retain selected upstream definitions, not their package imports."""
    tree = ast.parse(sources[name], filename=name)
    wanted = set(definitions) | set(constants)
    found = set()
    body = [ast.parse("from __future__ import annotations").body[0]]
    for node in tree.body:
        if isinstance(node, (ast.ClassDef, ast.FunctionDef)):
            key = node.name
        elif isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            key = node.targets[0].id
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            key = node.target.id
        else:
            continue
        if key in wanted:
            body.append(node)
            found.add(key)
    if found != wanted:
        raise AssertionError(f"missing source definitions: {name}: {sorted(wanted-found)}")
    mod = ModuleType(f"_hyperflow_cpu_oracle_{Path(name).stem}")
    vars(mod).update(namespace)
    exec(compile(ast.Module(body=body, type_ignores=[]), name, "exec", dont_inherit=True), vars(mod))
    return mod


class SourceProvenanceTests(unittest.TestCase):
    def test_public_source_bytes_are_pinned(self):
        self.assertEqual(set(checked_sources()), set(BLOBS))


class _Block:
    def __init__(self, transformer_name="transformer"):
        self.transformer_name = transformer_name

    def get_block_state(self, state):
        return state

    def set_block_state(self, state, block_state):
        if state is not block_state:
            raise AssertionError("fixture expected a single state object")


@unittest.skipUnless(ht.torch_available(), ht.TORCH_MISSING_REASON)
class PinnedTrajectoryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.torch = torch = ht.require_torch()
        sources = checked_sources()
        schedule = load_definitions(sources, "schedule.py", {"torch": torch},
            definitions=("sigma_grid", "shift_sigmas", "build_row_time_pairs"),
            constants=("SIGMA_GRIDS", "VIDEO_SHIFT", "AUDIO_SHIFT", "DEFAULT_STEPS"))
        cls.scheduler = load_definitions(sources, "scheduling_minimax_h3.py", dict(
            torch=torch, dataclass=dataclass, BaseOutput=object,
            register_to_config=lambda f: f, ConfigMixin=type("ConfigMixin", (), {}),
            SchedulerMixin=type("SchedulerMixin", (), {}),
        ), definitions=("MiniMaxH3Scheduler", "MiniMaxH3SchedulerOutput")).MiniMaxH3Scheduler
        cls.blocks = load_definitions(sources, "blocks.py", vars(schedule) | dict(
            inspect=inspect, MiniMaxH3SetTimestepsStep=_Block, MiniMaxH3LoopDenoiser=_Block,
        ), definitions=("FlashSetTimestepsStep", "FlashLoopDenoiser"))
        cls.update = load_definitions(sources, "denoise.py", dict(torch=torch, ModularPipelineBlocks=_Block),
            definitions=("MiniMaxH3LoopSchedulerStep",)).MiniMaxH3LoopSchedulerStep

    def fixture(self, task="fl2va", spec=ht.PINNED_ARCH):
        t = self.torch
        n = 2 if task == "fl2va" else 0
        text_rows, target_rows, audio_rows = 3, 5, 4
        video_rows = n + target_rows
        audio_start = text_rows + n
        video_start = audio_start + audio_rows
        total = video_start + target_rows
        # Non-contiguous input and a signed zero anchor exercise retaining, not
        # recomputing or re-casting, already augmented conditioning rows.
        vdim = spec.in_channels * (spec.patch_size[0] * spec.patch_size[1] * spec.patch_size[2])
        video = t.linspace(-0.812, 0.721, video_rows * vdim, dtype=t.float32, device="cpu").reshape(vdim, video_rows).T
        if n:
            video[0, 0] = -0.0
        pos = t.arange(total * 3, dtype=t.float64, device="cpu").reshape(total, 3)
        pos[0, 0] = 1.0 + 2 ** -45
        return dict(
            task=task, video_latents=video,
            audio_latents=t.linspace(0.773, -0.592, audio_rows * spec.audio_in_channels, dtype=t.float32,
                                    device="cpu").reshape(audio_rows, spec.audio_in_channels),
            encoder_hidden_states=t.linspace(-0.5, 0.25, text_rows * spec.text_dim, dtype=t.bfloat16,
                                            device="cpu").reshape(1, text_rows, spec.text_dim),
            position_ids=pos,
            token_tags=t.tensor(([1, 0, 1] if n else [1] * text_rows) + [0] * n + [2] * audio_rows + [0] * target_rows,
                                dtype=t.long, device="cpu"),
            text_indices=t.arange(text_rows, dtype=t.long, device="cpu"),
            audio_indices=t.arange(audio_start, video_start, dtype=t.long, device="cpu"),
            video_indices=t.tensor([*range(text_rows, audio_start), *range(video_start, total)], dtype=t.long, device="cpu"),
            num_condition_video_rows=n, keyframe_noise_aug=0.66 if n else None, spec=spec,
        )

    def assert_words(self, lhs, rhs):
        self.assertEqual((lhs.shape, lhs.dtype, lhs.device), (rhs.shape, rhs.dtype, rhs.device))
        self.assertTrue(self.torch.equal(lhs.contiguous().view(self.torch.uint8), rhs.contiguous().view(self.torch.uint8)))

    def velocities(self, inputs, n, step):
        t = self.torch
        dtype = (t.bfloat16, t.float16, t.float32)[step % 3]
        pair_t = inputs["timestep"][inputs["timestep_indices"]]
        pair_r = inputs["endpoint_timestep"][inputs["timestep_indices"]]
        video, audio = inputs["hidden_states"], inputs["audio_hidden_states"]
        # Both heads depend on the current latents and the row's dual clock.
        v = (video * -0.46 + (pair_r - pair_t)[inputs["video_indices"]][None, :, None] + 0.53).to(dtype)
        a = (audio * 0.31 - (pair_r + pair_t)[inputs["audio_indices"]][None, :, None] - 0.99).to(dtype)
        v[:, :n] = float("nan")  # publisher never reads these condition predictions
        return v, a

    def source_run(self, inputs):
        t = self.torch
        n = inputs["num_condition_video_rows"]
        snapshots, sigma_as_x0 = [], {"video": [], "audio": []}
        layout = {k: inputs[k] for k in ("token_tags", "position_ids", "video_indices", "audio_indices", "text_indices")}
        test = self

        class Transformer:
            def forward(self, hidden_states, audio_hidden_states, encoder_hidden_states, timestep, endpoint_timestep,
                        timestep_indices, token_tags, position_ids, video_indices, audio_indices, text_indices,
                        return_dict, attention_kwargs):
                values = locals().copy()
                kwargs = {k: values[k] for k in inspect.signature(self.forward).parameters if k != "attention_kwargs"}
                snapshots.append({key: x.clone() if t.is_tensor(x) else x for key, x in kwargs.items()})
                return test.velocities(kwargs, n, len(snapshots) - 1)

            __call__ = forward

        state = SimpleNamespace(**layout, attention_kwargs=None, denoiser_input_fields=layout,
                                num_inference_steps=6, num_condition_video_rows=n, num_condition_audio_rows=0,
                                latents=inputs["video_latents"].clone(), audio_latents=inputs["audio_latents"].clone(),
                                prompt_embeds=inputs["encoder_hidden_states"])
        components = SimpleNamespace(_execution_device=t.device("cpu"), keyframe_noise_aug=inputs["keyframe_noise_aug"] or 0.0,
                                     scheduler=self.scheduler(12.0), audio_scheduler=self.scheduler(3.0), transformer=Transformer())
        self.blocks.FlashSetTimestepsStep()(components, state)
        forward = self.blocks.FlashLoopDenoiser()
        update = self.update()
        for i, time in enumerate(state.timesteps):
            forward(components, state, i, time)
            # Wrong but plausible comparator: use stored sigma for x0, too.
            for role, sched, x, pred in (
                ("video", components.scheduler, state.latents[n:], state.noise_pred[0, n:]),
                ("audio", components.audio_scheduler, state.audio_latents, state.audio_noise_pred[0]),
            ):
                cur, nxt = sched.sigmas[i:i + 2]
                ratio = nxt / cur
                sigma_as_x0[role].append(ratio * x + (1 - ratio) * (x + cur * pred.float()))
            update(components, state, i, time)
        self.assertEqual((components.scheduler.step_index, components.audio_scheduler.step_index), (6, 6))
        return state, snapshots, components, sigma_as_x0

    def test_six_steps_match_publisher_blocks_and_scheduler_word_for_word(self):
        t = self.torch
        for task in ("t2va", "fl2va"):
            with self.subTest(task=task):
                inputs = self.fixture(task)
                n = inputs["num_condition_video_rows"]
                state, snapshots, components, wrong = self.source_run(inputs)
                before = {name: x.clone() for name, x in inputs.items() if t.is_tensor(x)}
                seen = []

                def callback(step):
                    i, args = step.index, step.model_inputs
                    seen.append(i)
                    self.assertEqual(set(args), set(snapshots[i]))
                    for name, ref in snapshots[i].items():
                        if t.is_tensor(ref):
                            self.assert_words(args[name], ref)
                        else:
                            self.assertEqual(args[name], ref)
                    self.assertEqual(step.video_time, (float(state.timesteps[i]), float(1.0 - components.scheduler.sigmas[i + 1])))
                    self.assertEqual(step.audio_time, (float(state.audio_timesteps[i]), float(1.0 - components.audio_scheduler.sigmas[i + 1])))
                    velocity = self.velocities(args, n, i)
                    # No input owner or later step should observe these writes.
                    for x in args.values():
                        if t.is_tensor(x):
                            x.zero_()
                    return velocity

                global_state = t.random.get_rng_state().clone()
                with patch.object(t, "randn", side_effect=AssertionError("unexpected noise")), \
                        patch.object(t, "randn_like", side_effect=AssertionError("unexpected noise")):
                    candidate = trajectory.run_cpu_packed_trajectory(**inputs, velocity_fixture=callback)
                self.assertEqual(seen, list(range(6)))
                self.assertEqual((candidate.generator_calls, candidate.renoise_draws), (6, 0))
                self.assert_words(t.random.get_rng_state(), global_state)
                self.assert_words(candidate.video_latents, state.latents)
                self.assert_words(candidate.audio_latents, state.audio_latents)
                self.assert_words(candidate.target_video_latents, state.latents[n:])
                if n:
                    self.assert_words(candidate.video_latents[:n], before["video_latents"][:n])
                for name, x in before.items():
                    self.assert_words(inputs[name], x)
                first_v_t, first_v_r, first_a_t, first_a_r = candidate.clocks[0]
                self.assertEqual((first_v_t, first_a_t), (0.0, 0.0))
                self.assertNotEqual(first_v_r, first_a_r)
                self.assertEqual(candidate.clocks[-1][1::2], (1.0, 1.0))
                # Demonstrate that the exact test cannot pass by substituting
                # stored sigma into x0 at the final evaluation.
                self.assertGreater(int((candidate.target_video_latents != wrong["video"][-1]).sum()), 0)
                self.assertGreater(int((candidate.audio_latents != wrong["audio"][-1]).sum()), 0)

    def test_rejects_wrong_task_layout_dtype_and_non_cpu_before_callback(self):
        from torch._subclasses.fake_tensor import FakeTensorMode

        t = self.torch
        inputs = self.fixture()
        fake_positions = FakeTensorMode().from_tensor(inputs["position_ids"])
        self.assertEqual(fake_positions.device.type, "cpu")
        bad = (
            ({"task": "ref2va"}, "requires T2VA or FL2VA"),
            ({"task": "t2va"}, "conditioning rows must agree"),
            ({"num_condition_video_rows": 0}, "conditioning rows must agree"),
            ({"keyframe_noise_aug": None}, "keyframe_noise_aug"),
            ({"video_latents": inputs["video_latents"].half()}, "packed FP32"),
            ({"audio_latents": inputs["audio_latents"][None]}, "packed FP32"),
            ({"encoder_hidden_states": inputs["encoder_hidden_states"].half()}, "BF16"),
            ({"audio_indices": inputs["audio_indices"] + 1}, "audio_indices"),
            ({"position_ids": fake_positions}, "CPU strided"),
            ({"position_ids": inputs["position_ids"].to("meta")}, "CPU strided"),
            ({"position_ids": t.cat([inputs["position_ids"], inputs["position_ids"][:1]])}, "unpadded FP64"),
            ({"position_ids": t.full_like(inputs["position_ids"], float("nan"))}, "must be finite"),
            ({"encoder_hidden_states": inputs["encoder_hidden_states"][:, :1].expand(1, 4097, -1)}, "CPU packed-row"),
        )
        callback = Mock(side_effect=AssertionError("invalid input reached model"))
        for changes, message in bad:
            with self.subTest(case=tuple(changes), message=message), self.assertRaisesRegex(ValueError, message):
                trajectory.run_cpu_packed_trajectory(**(inputs | changes), velocity_fixture=callback)
        callback.assert_not_called()

    def test_rejects_bad_head_and_nonfinite_target_or_update(self):
        t = self.torch
        inputs = self.fixture()
        n = inputs["num_condition_video_rows"]
        shape = tuple(inputs["video_latents"].shape)
        video = t.ones((1, *shape), dtype=t.float32, device="cpu")
        audio = t.ones_like(inputs["audio_latents"])[None]
        for result, reason in ((video, "video and audio head"), ((video[:, n:], audio), "all packed modality rows"),
                               ((video, audio.double()), "floating dtype"), ((video, audio.to("meta")), "CPU strided"),
                               ((video, audio * float("inf")), "target velocity must be finite")):
            callback = Mock(return_value=result)
            with self.subTest(reason=reason), self.assertRaisesRegex(ValueError, reason):
                trajectory.run_cpu_packed_trajectory(**inputs, velocity_fixture=callback)
            callback.assert_called_once()
        max_f32 = t.finfo(t.float32).max
        full = t.full_like(inputs["video_latents"], max_f32)
        with self.assertRaisesRegex(ValueError, "FP32 target update must remain finite"):
            trajectory.run_cpu_packed_trajectory(**(inputs | {"video_latents": full}),
                                                 velocity_fixture=lambda step: (full[None], audio))

    def test_inherited_default_device_cannot_move_cpu_fixture(self):
        t = self.torch
        inputs = self.fixture()
        n = inputs["num_condition_video_rows"]
        with t.device("meta"):
            candidate = trajectory.run_cpu_packed_trajectory(**inputs,
                velocity_fixture=lambda step: self.velocities(step.model_inputs, n, step.index))
        self.assertEqual((candidate.video_latents.device.type, candidate.audio_latents.device.type), ("cpu", "cpu"))

    def test_tiny_local_graph_accepts_both_heads_over_six_calls(self):
        t = self.torch
        model_module = ht.load_model_module()
        spec = model_module.mini_spec()
        model = model_module.build_model(spec, attention_backend_name="math", device="cpu")
        model_module.random_init_(model)
        cases = []

        def callback(step):
            cases.append(step.index)
            return model(**step.model_inputs)

        inputs = self.fixture(spec=spec)
        result = trajectory.run_cpu_packed_trajectory(**inputs, velocity_fixture=callback)
        self.assertEqual(cases, list(range(6)))
        self.assertEqual((result.target_video_latents.shape, result.audio_latents.shape), ((5, 1), (4, 1)))
        self.assertTrue(t.isfinite(result.video_latents).all() and t.isfinite(result.audio_latents).all())


if __name__ == "__main__":
    unittest.main()
