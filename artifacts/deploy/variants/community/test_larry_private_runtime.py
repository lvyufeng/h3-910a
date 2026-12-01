"""Tests for the isolated Larry private-runtime binding.

Torch- and device-free. The torché parts of ``larry_native_denoise`` are driven
through fake ops, and the fake ops already exist in this package's test suite
patterns; the point here is the *wiring*: release/response pins, the
seed/seed+1 generator split, same-request branch ownership, half-arithmetic
preservation, packing refusal, canary restore and the absence of any precision
claim.
"""

from __future__ import annotations

import ast
import hashlib
import sys
import unittest
from dataclasses import dataclass, field
from pathlib import Path

PACKAGE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(PACKAGE_DIR))

import community_contract as CC  # noqa: E402
import larry_native_denoise as ND  # noqa: E402
import larry_private_runtime as L  # noqa: E402
import larry_sampler as VS  # noqa: E402

HALF = {"float16": 2, "bfloat16": 2}
ROWS_VIDEO = 4
ROWS_AUDIO = 4
WIDTH_VIDEO = 96
WIDTH_AUDIO = 32


class FakeTensor:
    """Flat values with shape/dtype/device, plus the ops the bridge calls."""

    def __init__(self, shape, values, dtype, device="fake:0"):
        self.shape = tuple(shape)
        self.values = tuple(values)
        self.dtype = dtype
        self.device = device

    def reshape(self, *shape):
        dims = [int(dim) for dim in shape]
        if -1 in dims:
            if dims.count(-1) > 1:
                raise ValueError("only one inferred dimension is allowed")
            known = 1
            for dim in dims:
                if dim != -1:
                    known *= dim
            if known == 0 or len(self.values) % known:
                raise ValueError("reshape would change the element count")
            dims[dims.index(-1)] = len(self.values) // known
        total = 1
        for dim in dims:
            total *= dim
        if total != len(self.values):
            raise ValueError("reshape would change the element count")
        return FakeTensor(tuple(dims), self.values, self.dtype, self.device)

    # -- arithmetic the vendor sampler performs on half tensors ---------
    def _combine(self, other, fn):
        if isinstance(other, FakeTensor):
            if other.shape != self.shape:
                raise ValueError("fake tensor arithmetic shape mismatch")
            values = [fn(a, b) for a, b in zip(self.values, other.values)]
        else:
            values = [fn(a, other) for a in self.values]
        return FakeTensor(self.shape, tuple(values), self.dtype, self.device)

    def __neg__(self):
        return FakeTensor(self.shape, tuple(-v for v in self.values), self.dtype, self.device)

    def __add__(self, other):
        return self._combine(other, lambda a, b: a + b)

    def __radd__(self, other):
        return self.__add__(other)

    def __sub__(self, other):
        return self._combine(other, lambda a, b: a - b)

    def __mul__(self, other):
        return self._combine(other, lambda a, b: a * b)

    def __rmul__(self, other):
        return self.__mul__(other)

    def __truediv__(self, other):
        return self._combine(other, lambda a, b: a / b)

    def __getitem__(self, index):
        if not isinstance(index, int):
            raise TypeError("fake tensors support only integer indexing")
        if not self.shape or index >= self.shape[0] or index < 0:
            raise IndexError("fake tensor index out of range")
        remaining = self.shape[1:]
        width = 1
        for dim in remaining:
            width *= dim
        start = index * width
        return FakeTensor(remaining, self.values[start:start + width], self.dtype, self.device)

    def permute(self, *axes):
        if len(axes) != len(self.shape):
            raise ValueError("permute rank mismatch")
        # Build the permutation explicitly so digests are order-sensitive.
        strides = [1] * len(self.shape)
        for index in range(len(self.shape) - 2, -1, -1):
            strides[index] = strides[index + 1] * self.shape[index + 1]
        # Permutation of values: destination coords are permuted source coords.
        new_shape = tuple(self.shape[axis] for axis in axes)
        result = [0.0] * len(self.values)
        new_strides = [1] * len(new_shape)
        for index in range(len(new_shape) - 2, -1, -1):
            new_strides[index] = new_strides[index + 1] * new_shape[index + 1]
        for flat in range(len(self.values)):
            dest = []
            rest = flat
            for stride, dim in zip(new_strides, new_shape):
                dest.append(rest // stride)
                rest %= stride
            source_coords = [0] * len(self.shape)
            for dest_axis, source_axis in enumerate(axes):
                source_coords[source_axis] = dest[dest_axis]
            source_flat = 0
            for coord, stride in zip(source_coords, strides):
                source_flat += coord * stride
            result[flat] = self.values[source_flat]
        return FakeTensor(new_shape, result, self.dtype, self.device)


class FakeGenerator:
    """Deterministic per-seed stream that records its identity and draws."""

    def __init__(self, seed):
        self.seed = int(seed)
        self.draws = 0

    def next_value(self):
        self.draws += 1
        digest = hashlib.sha256(f"{self.seed}:{self.draws}".encode()).digest()
        return (int.from_bytes(digest[:4], "big") / 2**32) - 0.5


class FakeTorch:
    float16 = "float16"
    bfloat16 = "bfloat16"
    float32 = "float32"

    def __init__(self):
        self.isfinite = lambda tensor: all(abs(v) < 1e30 for v in tensor.values)


class FakeOps:
    """Full ops surface used by the bridge + the seeded noise source."""

    def __init__(self):
        self.torch = FakeTorch()
        self.generators = []
        self.rng_calls = []

    # -- RNG -----------------------------------------------------------
    def generator(self, seed, device=None):
        generator = FakeGenerator(seed)
        generator.device = device
        self.generators.append(generator)
        return generator

    def randn(self, shape, generator, *, dtype, device):
        if not isinstance(generator, FakeGenerator):
            raise TypeError("expected the fake generator")
        total = 1
        for dim in shape:
            total *= int(dim)
        self.rng_calls.append((tuple(shape), generator.seed, dtype, device))
        return FakeTensor(shape, tuple(generator.next_value() for _ in range(total)), dtype, device)

    # -- tensor primitives --------------------------------------------
    def clone(self, x):
        return FakeTensor(x.shape, x.values, x.dtype, x.device)

    def permute(self, x, axes):
        return x.permute(*axes)

    def select(self, x, rows):
        if not x.shape:
            raise ValueError("select on a scalar")
        width = x.shape[1] if len(x.shape) > 1 else 1
        values = []
        for row in rows:
            values.extend(x.values[row * width:(row + 1) * width])
        return FakeTensor((len(rows), width), values, x.dtype, x.device)

    def put(self, dst, rows, src):
        """In-place, like ``tensor[index] = src``."""
        width = dst.shape[1]
        values = list(dst.values)
        for index, row in enumerate(rows):
            start = row * width
            values[start:start + width] = src.values[index * width:(index + 1) * width]
        dst.values = tuple(values)
        return dst

    def cast_like(self, x, like):
        return FakeTensor(x.shape, x.values, like.dtype, like.device)

    def dtype(self, x):
        return x.dtype

    def device(self, x):
        return x.device

    def sequence(self, x):
        return tuple(int(v) for v in x.values)

    def digest(self, x):
        payload = repr((x.shape, tuple(round(v, 12) for v in x.values), x.dtype)).encode()
        return hashlib.sha256(payload).hexdigest()

    def is_finite(self, x):
        return all(v == v and abs(v) != float("inf") for v in x.values)

    def current_device_check(self, x):
        if x.device == "cpu":
            raise ValueError("request tensor is not on the compute device")


@dataclass
class FakeBranch:
    """Mirrors the pinned MiniMaxH3DenoiseBranch attribute surface."""

    seq_len: int
    used_len: int
    img_pos: object
    audio_pos: object
    update_mask: object
    audio_update_mask: object
    token_tags_dev: object


def fake_branch(layout, ops):
    return FakeBranch(
        seq_len=layout.seq_len,
        used_len=layout.used_len,
        img_pos=FakeTensor((len(layout.video_positions),), layout.video_positions, "int64"),
        audio_pos=FakeTensor((len(layout.audio_positions),), layout.audio_positions, "int64"),
        update_mask=FakeTensor((len(layout.update_mask if hasattr(layout, "update_mask") else layout.video_update),), layout.video_update, "bool"),
        audio_update_mask=FakeTensor((len(layout.audio_update),), layout.audio_update, "bool"),
        token_tags_dev=FakeTensor((len(layout.token_tags),), layout.token_tags, "int64"),
    )


def make_layout(ops, *, task="t2va", video_anchors=0, audio_anchors=0, seq_len=None):
    """Build a Layout + matching packed rows for the fake bridge."""
    text = tuple(range(3))
    video_count = ROWS_VIDEO + video_anchors
    audio_count = ROWS_AUDIO + audio_anchors
    video_positions = tuple(range(3, 3 + video_count))
    audio_positions = tuple(range(video_positions[-1] + 1, video_positions[-1] + 1 + audio_count))
    used = len(text) + len(video_positions) + len(audio_positions)
    padding = max(0, (seq_len or used) - used)
    tags = [1] * len(text) + [0] * len(video_positions) + [2] * len(audio_positions) + [-1] * padding
    video_update = tuple([False] * video_anchors + [True] * ROWS_VIDEO)
    audio_update = tuple([False] * audio_anchors + [True] * ROWS_AUDIO)
    layout = ND.Layout(
        seq_len=used + padding,
        used_len=used,
        text_positions=text,
        video_positions=video_positions,
        audio_positions=audio_positions,
        video_update=video_update,
        audio_update=audio_update,
        token_tags=tuple(tags),
    )
    return layout


@dataclass
class FakePlan:
    module: str
    role: str = "row"
    rank: int = 64
    input_size: int = WIDTH_VIDEO
    output_size: int = WIDTH_VIDEO


@dataclass
class FakeBinding:
    module: object
    plan: FakePlan
    original: object = None
    replacement: object = None
    hits: int = 0
    restored: bool = False


@dataclass
class FakeModule:
    name: str
    forward: object

    def __call__(self, value):
        return self.forward(value)


@dataclass
class FakeModel:
    modules: dict = field(default_factory=dict)

    def get_submodule(self, name):
        return self.modules[name]


@dataclass
class FakeInstallation:
    bindings: list
    receipt: dict
    caches: list = field(default_factory=list)
    restored: bool = False

    def restore(self):
        if self.restored:
            raise RuntimeError("already restored")
        for binding in self.bindings:
            binding.restored = True
        self.restored = True
        return {"restored": True, "projections": len(self.bindings), "total_hits": 0}


def base_request(**overrides):
    kwargs = dict(
        alias=CC.LARRY.alias,
        task="t2va",
        seed=1234,
        precision="fp16-candidate",
        acknowledge_fp16_candidate=True,
    )
    kwargs.update(overrides)
    return ND.Request(**kwargs)


def fake_rows(ops, rows, width, dtype="float16", device="fake:0", seed=0):
    generator = FakeGenerator(seed)
    values = tuple(generator.next_value() * 0.1 for _ in range(rows * width))
    return FakeTensor((rows, width), values, dtype, device)


def make_call(layout, *, raw_dtype="float32", scale=0.0):
    """A tagged native call returning FP32 raw logits of the full packed shapes."""

    class Call:
        contract = ND.RAW_CONTRACT
        native_model_bound = True
        pdd = edit = locked_audio = False
        calls = 0

        def __call__(self, step):
            Call.calls += 1
            video = FakeTensor(step.video_rows.shape, tuple(v + scale for v in step.video_rows.values), raw_dtype, step.video_rows.device)
            audio = FakeTensor(step.audio_rows.shape, tuple(a + scale for a in step.audio_rows.values), raw_dtype, step.audio_rows.device)
            return ND.NativeLogits(video, audio, step.sigma_video, ND.RAW_CONTRACT)

    return Call()


def make_noise_receipt(ops, layout, request, video_rows, audio_rows, *, mode="device-seeded-candidate"):
    video_targets = ops.select(video_rows, layout.video_targets)
    audio_targets = ops.select(audio_rows, layout.audio_targets)
    receipt = ND.NoiseReceipt(
        mode,
        request.seed,
        request.seed + 1,
        "fake:0",
        ops.digest(video_targets),
        ops.digest(audio_targets),
        "unit-test exact values",
    )
    return receipt


class ReleasePinTests(unittest.TestCase):
    def test_pin_matches_the_audited_release(self):
        pin = L.ReleasePin.from_contract()
        self.assertEqual(pin.alias, CC.LARRY.alias)
        self.assertEqual(pin.sha256, CC.LARRY.sha256)
        self.assertEqual(pin.size, CC.LARRY.size)
        self.assertEqual(pin.partition, "FL2VA")

    def test_require_accepts_the_audited_identity(self):
        pin = L.ReleasePin.from_contract()
        self.assertIs(pin.require(alias=CC.LARRY.alias, sha256=CC.LARRY.sha256, size=CC.LARRY.size), pin)

    def test_require_refuses_other_alias_digest_or_size(self):
        pin = L.ReleasePin.from_contract()
        with self.assertRaises(L.LarryRuntimeError):
            pin.require(alias="minimax-h3-singularity-v2-ref2va", sha256=CC.LARRY.sha256, size=CC.LARRY.size)
        with self.assertRaises(L.LarryRuntimeError):
            pin.require(alias=CC.LARRY.alias, sha256="0" * 64, size=CC.LARRY.size)
        with self.assertRaises(L.LarryRuntimeError):
            pin.require(alias=CC.LARRY.alias, sha256=CC.LARRY.sha256, size=CC.LARRY.size - 1)

    def test_pinned_constants_are_not_duplicated_by_hand(self):
        self.assertEqual(L.PINNED_ALIAS, CC.LARRY.alias)
        self.assertEqual(L.PINNED_SHA256, CC.LARRY.sha256)
        self.assertEqual(L.PINNED_SIZE, CC.LARRY.size)
        self.assertEqual(L.PINNED_PROJECTIONS, 259)
        self.assertEqual(L.EVALUATIONS, 6)


class ResponsePinTests(unittest.TestCase):
    def _receipt(self, **overrides):
        receipt = {
            "alias": CC.LARRY.alias,
            "task": "t2va",
            "evaluations": 6,
            "scheduler": ND.BRIDGE_SCHEDULER,
            "video_sigmas": list(ND.VIDEO_SIGMAS),
            "audio_sigmas": list(ND.AUDIO_SIGMAS),
            "raw_contract": ND.RAW_CONTRACT,
            "sampler_velocity_contract": VS.CONTRACT,
            "noise_mode": "device-seeded-candidate",
            "rng_device": "fake:0",
            "video_seed": 1234,
            "audio_seed": 1235,
            "precision": "fp16-candidate",
            "calls": [{}] * 6,
            "anchors_bitwise_preserved": True,
            "native_model_bound": True,
            "full_pipeline_or_video_verified": False,
            "cuda_bf16_rng_identity_claimed": False,
            "native_x0_scheduler_used": False,
            "flashgen_or_hf_fallback": False,
        }
        receipt.update(overrides)
        return receipt

    def test_accepts_a_correct_receipt(self):
        self.assertTrue(L.RESPONSE.validate(self._receipt())["anchors_bitwise_preserved"])

    def test_refuses_wrong_evaluation_count(self):
        with self.assertRaises(L.LarryRuntimeError):
            L.RESPONSE.validate(self._receipt(evaluations=5, calls=[{}] * 5))

    def test_refuses_mismatched_call_log(self):
        with self.assertRaises(L.LarryRuntimeError):
            L.RESPONSE.validate(self._receipt(calls=[{}] * 5))

    def test_refuses_wrong_sigma_ladders(self):
        with self.assertRaises(L.LarryRuntimeError):
            L.RESPONSE.validate(self._receipt(video_sigmas=[1.0] * 6))
        with self.assertRaises(L.LarryRuntimeError):
            L.RESPONSE.validate(self._receipt(audio_sigmas=[1.0] * 6))

    def test_refuses_wrong_scheduler_and_contracts(self):
        for key, value in (
            ("scheduler", "euler"),
            ("raw_contract", "velocity"),
            ("sampler_velocity_contract", "native"),
        ):
            with self.assertRaises(L.LarryRuntimeError):
                L.RESPONSE.validate(self._receipt(**{key: value}))

    def test_refuses_same_seed_audio(self):
        with self.assertRaises(L.LarryRuntimeError):
            L.RESPONSE.validate(self._receipt(audio_seed=1234))

    def test_refuses_changed_anchors(self):
        with self.assertRaises(L.LarryRuntimeError):
            L.RESPONSE.validate(self._receipt(anchors_bitwise_preserved=False))

    def test_refuses_unbound_native_model(self):
        with self.assertRaises(L.LarryRuntimeError):
            L.RESPONSE.validate(self._receipt(native_model_bound=False))

    def test_refuses_overclaims(self):
        for claim in L.FORBIDDEN_CLAIMS:
            with self.assertRaises(L.LarryRuntimeError):
                L.RESPONSE.validate(self._receipt(**{claim: True}))

    def test_refuses_missing_fields(self):
        receipt = self._receipt()
        del receipt["calls"]
        with self.assertRaises(L.LarryRuntimeError):
            L.RESPONSE.validate(receipt)


class SeededNoiseTests(unittest.TestCase):
    def setUp(self):
        self.ops = FakeOps()
        self.request = base_request()

    def _draw(self, **overrides):
        kwargs = dict(
            ops=self.ops,
            video_latent_shape=(1, 24, 1, 4, 4),
            audio_latent_shape=(1, 32, 2, 2),
            provenance="unit-test",
            rng_device="fake:0",
        )
        kwargs.update(overrides)
        return L.seeded_noise(self.request, **kwargs)

    def test_draws_video_with_seed_and_audio_with_seed_plus_one(self):
        video, audio, receipt = self._draw()
        self.assertEqual((receipt.video_seed, receipt.audio_seed), (self.request.seed, self.request.seed + 1))
        self.assertEqual([g.seed for g in self.ops.generators], [self.request.seed, self.request.seed + 1])
        self.assertEqual(self.ops.rng_calls[0][1], self.request.seed)
        self.assertEqual(self.ops.rng_calls[1][1], self.request.seed + 1)
        self.assertEqual(video.shape[1], 96)
        self.assertEqual(audio.shape[1], 32)

    def test_two_independent_generator_instances(self):
        self._draw()
        self.assertIsNot(self.ops.generators[0], self.ops.generators[1])

    def test_draws_in_external_latent_shape_then_packs(self):
        self._draw()
        shapes = [call[0] for call in self.ops.rng_calls]
        self.assertEqual(shapes, [(1, 24, 1, 4, 4), (1, 32, 2, 2)])
        # 24*2*4*4 == rows(2*4*4/4=8)... rows*96 = 768; and 32*2*8 == audio rows*32
        self.assertEqual(len(self.ops.rng_calls[0][0]), 5)
        self.assertEqual(len(self.ops.rng_calls[1][0]), 4)

    def test_state_dtype_follows_the_precision_lane(self):
        self._draw()
        self.assertEqual(self.ops.rng_calls[0][2], "float16")
        reference = base_request(precision="bf16-reference", acknowledge_fp16_candidate=False)
        ops = FakeOps()
        L.seeded_noise(
            reference,
            ops=ops,
            video_latent_shape=(1, 24, 1, 4, 4),
            audio_latent_shape=(1, 32, 2, 2),
            provenance="unit-test",
            rng_device="fake:0",
        )
        self.assertEqual(ops.rng_calls[0][2], "bfloat16")

    def test_requires_provenance_and_device(self):
        with self.assertRaises(L.LarryRuntimeError):
            self._draw(provenance="")
        with self.assertRaises(L.LarryRuntimeError):
            self._draw(rng_device="")

    def test_does_not_claim_rng_parity(self):
        source = (PACKAGE_DIR / "larry_private_runtime.py").read_text()
        self.assertIn("rng_parity_claimed", source)
        self.assertIn("False", source)
        self.assertNotIn("rng_parity_claimed\": True", source)


class BranchSurfaceTests(unittest.TestCase):
    """The fingerprint must use the REAL branch attribute names."""

    def test_pinned_attribute_list_matches_the_audited_class(self):
        self.assertEqual(
            set(L.PINNED_BRANCH_ATTRIBUTES),
            {"seq_len", "used_len", "img_pos", "audio_pos", "update_mask", "audio_update_mask", "token_tags_dev"},
        )

    def test_surface_accepts_a_real_shaped_branch(self):
        layout = make_layout(FakeOps())
        L.assert_branch_surface(fake_branch(layout, FakeOps()))

    def test_surface_refuses_device_only_names(self):
        class DeviceOnly:
            seq_len = 1
            used_len = 1
            img_pos_dev = audio_pos_dev = update_mask_dev = audio_update_mask_dev = token_tags_dev = None

        with self.assertRaises(L.LarryRuntimeError):
            L.assert_branch_surface(DeviceOnly())

    def test_surface_refuses_a_plain_object(self):
        with self.assertRaises(L.LarryRuntimeError):
            L.assert_branch_surface(object())

    def test_fingerprint_reads_host_side_positions(self):
        layout = make_layout(FakeOps())
        ops = FakeOps()
        fingerprint = L.BranchFingerprint.of(fake_branch(layout, ops), ops)
        self.assertEqual(fingerprint.video_positions, layout.video_positions)
        self.assertEqual(fingerprint.audio_positions, layout.audio_positions)
        self.assertEqual(fingerprint.token_tags, layout.token_tags)

    def test_source_pin_is_honest_about_non_vllm_classes(self):
        layout = make_layout(FakeOps())
        report = L.assert_pinned_native_sources(FakeModel, FakeBranch)
        self.assertFalse(report["checked"])
        self.assertIn("not from the pinned vllm_omni tree", report["reason"])

    def test_source_pin_refuses_a_wrong_digest_in_the_vllm_tree(self):
        class FakeNativeBranch:
            pass

        FakeNativeBranch.__module__ = "vllm_omni.fake"

        class FakeNativeModel:
            pass

        FakeNativeModel.__module__ = "vllm_omni.fake"
        with self.assertRaises(L.LarryRuntimeError):
            L.assert_pinned_native_sources(FakeNativeModel, FakeNativeBranch)

    def test_source_pin_requires_classes_when_asked(self):
        with self.assertRaises(L.LarryRuntimeError):
            L.assert_pinned_native_sources(require_classes=True)


class GeneratorDeviceTests(unittest.TestCase):
    """Generators are created on the requested rng_device, one per role."""

    def setUp(self):
        self.ops = FakeOps()
        self.request = base_request()

    def _draw(self, rng_device="npu:0"):
        return L.seeded_noise(
            self.request,
            ops=self.ops,
            video_latent_shape=(1, 24, 1, 4, 4),
            audio_latent_shape=(1, 32, 2, 2),
            provenance="unit-test",
            rng_device=rng_device,
        )

    def test_generators_are_bound_to_the_requested_device(self):
        self._draw("npu:0")
        self.assertEqual([generator.device for generator in self.ops.generators], ["npu:0", "npu:0"])

    def test_zero_npu_alias_and_device_object_are_passed_through(self):
        for rng_device in (0, "npu"):
            ops = FakeOps()
            L.seeded_noise(
                self.request,
                ops=ops,
                video_latent_shape=(1, 24, 1, 4, 4),
                audio_latent_shape=(1, 32, 2, 2),
                provenance="unit-test",
                rng_device=rng_device,
            )
            self.assertEqual([generator.device for generator in ops.generators], [rng_device, rng_device])

    def test_same_requested_device_for_both_roles_but_separate_streams(self):
        self._draw("npu:0")
        self.assertIsNot(self.ops.generators[0], self.ops.generators[1])
        self.assertEqual([g.seed for g in self.ops.generators], [self.request.seed, self.request.seed + 1])
        self.assertEqual([call[3] for call in self.ops.rng_calls], ["npu:0", "npu:0"])


class PrivateRuntimeTests(unittest.TestCase):
    def setUp(self):
        self.ops = FakeOps()
        self.request = base_request()
        self.layout = make_layout(self.ops)

    def _model_and_installation(self, *, count=259):
        modules = {}
        bindings = []
        for index in range(count):
            name = f"blocks.{index}.linear"
            module = FakeModule(name, forward=None)
            binding = FakeBinding(module=module, plan=FakePlan(module=name))
            binding.replacement = lambda value: ("cand", value)
            binding.original = lambda value: ("base", value)
            module.forward = binding.replacement
            modules[name] = module
            bindings.append(binding)
        model = FakeModel(modules=modules)
        installation = FakeInstallation(bindings=bindings, receipt={"alias": CC.LARRY.alias})
        return model, installation

    def _bind(self, **overrides):
        model, installation = self._model_and_installation(count=overrides.pop("count", 259))
        # bind_native_branch is pinned to real model/branch sources, so the unit
        # test exercises the runtime's own guards through an explicit seam.
        runtime = L.PrivateRuntime(
            request=self.request,
            model=model,
            branch=overrides.pop("branch", fake_branch(self.layout, self.ops)),
            installation=installation,
            call=make_call(self.layout),
            layout=self.layout,
            ops=self.ops,
            fingerprint=L.BranchFingerprint(
                seq_len=self.layout.seq_len,
                used_len=self.layout.used_len,
                video_positions=self.layout.video_positions,
                audio_positions=self.layout.audio_positions,
                token_tags=self.layout.token_tags,
            ),
        )
        return runtime, model, installation

    def test_same_branch_accepted_other_branch_refused(self):
        runtime, _, _ = self._bind()
        runtime.require_same_branch(runtime.branch)
        with self.assertRaises(L.LarryRuntimeError):
            runtime.require_same_branch(object())

    def test_layout_change_under_the_runtime_is_refused(self):
        runtime, _, _ = self._bind()
        runtime.branch.img_pos = FakeTensor((1,), (0,), "int64")
        runtime.branch.token_tags_dev = FakeTensor((1,), (0,), "int64")
        with self.assertRaises(L.LarryRuntimeError):
            runtime.require_same_branch(runtime.branch)

    def test_run_executes_exactly_six_evaluations_and_validates_receipt(self):
        runtime, _, _ = self._bind()
        video = fake_rows(self.ops, len(self.layout.video_positions), WIDTH_VIDEO)
        audio = fake_rows(self.ops, len(self.layout.audio_positions), WIDTH_AUDIO, seed=9)
        receipt = make_noise_receipt(self.ops, self.layout, self.request, video, audio)
        out_video, out_audio, validated = runtime.run(
            video_rows=video, audio_rows=audio, noise_receipt=receipt
        )
        self.assertEqual(validated["evaluations"], 6)
        self.assertEqual(len(validated["calls"]), 6)
        self.assertEqual(out_video.shape, video.shape)
        self.assertEqual(out_audio.shape, audio.shape)
        self.assertFalse(validated["full_pipeline_or_video_verified"])
        self.assertFalse(validated["precision_claimed"] if "precision_claimed" in validated else False)

    def test_run_preserves_half_state_dtype(self):
        runtime, _, _ = self._bind()
        video = fake_rows(self.ops, len(self.layout.video_positions), WIDTH_VIDEO)
        audio = fake_rows(self.ops, len(self.layout.audio_positions), WIDTH_AUDIO, seed=9)
        receipt = make_noise_receipt(self.ops, self.layout, self.request, video, audio)
        out_video, out_audio, _ = runtime.run(video_rows=video, audio_rows=audio, noise_receipt=receipt)
        self.assertEqual(out_video.dtype, "float16")
        self.assertEqual(out_audio.dtype, "float16")

    def test_run_without_noise_or_receipt_is_refused(self):
        runtime, _, _ = self._bind()
        with self.assertRaises(L.LarryRuntimeError):
            runtime.run()
        video = fake_rows(self.ops, len(self.layout.video_positions), WIDTH_VIDEO)
        audio = fake_rows(self.ops, len(self.layout.audio_positions), WIDTH_AUDIO, seed=9)
        with self.assertRaises(L.LarryRuntimeError):
            runtime.run(video_rows=video, audio_rows=audio)

    def test_unsupported_packing_is_refused(self):
        anchored = make_layout(self.ops, video_anchors=2)
        with self.assertRaises(ValueError):
            anchored.validate(base_request(task="t2va"))
        # ref2va without declared anchors is likewise refused by the bridge
        with self.assertRaises(ValueError):
            make_layout(self.ops).validate(base_request(task="ref2va", anchor_evidence="none"))

    def test_padding_requires_evidence(self):
        padded = make_layout(self.ops, seq_len=200)
        with self.assertRaises(ValueError):
            padded.validate(self.request)
        document = base_request(padding_evidence="verified suffix mask receipt")
        padded.validate(document)

    def test_status_makes_no_measurement_claims(self):
        runtime, _, _ = self._bind()
        status = runtime.status()
        self.assertEqual(status["projections_bound"], 259)
        self.assertFalse(status["full_av_verified"])
        self.assertFalse(status["pipeline_verified"])
        self.assertFalse(status["precision_claimed"])
        self.assertFalse(status["rng_parity_claimed"])
        self.assertEqual(status["canary_layers_verified"], 0)

    def test_restore_restores_installation_and_refuses_reuse(self):
        runtime, _, installation = self._bind()
        report = runtime.restore()
        self.assertTrue(report["restored"])
        self.assertTrue(installation.restored)
        with self.assertRaises(L.LarryRuntimeError):
            runtime.restore()
        with self.assertRaises(L.LarryRuntimeError):
            runtime.run()

    def test_bind_refuses_missing_or_restored_installation(self):
        model, installation = self._model_and_installation(count=259)
        with self.assertRaises(L.LarryRuntimeError):
            L.PrivateRuntime.bind(model, object(), installation=None, request=self.request)
        installation.restored = True
        with self.assertRaises(L.LarryRuntimeError):
            L.PrivateRuntime.bind(model, object(), installation=installation, request=self.request)

    def test_bind_refuses_incomplete_projection_set(self):
        model, installation = self._model_and_installation(count=258)
        with self.assertRaises(L.LarryRuntimeError):
            L.PrivateRuntime.bind(model, object(), installation=installation, request=self.request)

    def test_bind_refuses_wrong_release_pin(self):
        model, installation = self._model_and_installation(count=259)
        with self.assertRaises(L.LarryRuntimeError):
            L.PrivateRuntime.bind(
                model, object(), installation=installation, request=self.request, sha256="0" * 64
            )


class CanaryTests(unittest.TestCase):
    def _setup(self, module_name="blocks.0.linear"):
        module = FakeModule(module_name, forward=None)
        binding = FakeBinding(module=module, plan=FakePlan(module=module_name, role="row"))
        binding.original = lambda value: FakeTensor((2,), (1.0, 2.0), "float16")
        binding.replacement = lambda value: FakeTensor((2,), (3.0, 4.0), "float16")
        module.forward = binding.replacement
        installation = FakeInstallation(bindings=[binding] * 259, receipt={})
        model = FakeModel(modules={module_name: module})
        return model, installation, module, binding

    def test_canary_runs_true_layer_both_ways_and_restores_candidate(self):
        model, installation, module, binding = self._setup()
        report = L.canary_single_layer(model, installation, "blocks.0.linear", "x", ops=FakeOps())
        self.assertEqual(report["module"], "blocks.0.linear")
        self.assertTrue(report["candidate_differs_from_baseline"])
        self.assertEqual(module.forward, binding.replacement)
        self.assertFalse(report["precision_claimed"])
        self.assertFalse(report["full_model_or_av_verified"])

    def test_canary_refuses_unbound_layer(self):
        model, installation, _, _ = self._setup()
        with self.assertRaises(L.LarryRuntimeError):
            L.canary_single_layer(model, installation, "blocks.99.linear", "x", ops=FakeOps())

    def test_canary_refuses_mismatched_module_identity(self):
        model, installation, module, _ = self._setup()
        model.modules["blocks.0.linear"] = FakeModule("blocks.0.linear", forward=None)
        with self.assertRaises(L.LarryRuntimeError):
            L.canary_single_layer(model, installation, "blocks.0.linear", "x", ops=FakeOps())

    def test_canary_refuses_restored_installation(self):
        model, installation, _, _ = self._setup()
        installation.restored = True
        with self.assertRaises(L.LarryRuntimeError):
            L.canary_single_layer(model, installation, "blocks.0.linear", "x", ops=FakeOps())


class InstallerProofTests(unittest.TestCase):
    def test_plan_is_not_applied_and_names_its_edits(self):
        plan = L.installer_plan()
        self.assertFalse(plan["applied"])
        self.assertFalse(plan["live_runtime_written"])
        self.assertEqual(len(plan["edits"]), len(L.INSTALLER_POINTS))
        self.assertTrue(all({"module", "attribute", "replacement"} <= set(edit) for edit in plan["edits"]))

    def test_syntax_proof_compiles_without_executing(self):
        source = "def install(context):\n    return context\n"
        proof = L.syntax_proof(source)
        self.assertTrue(proof["parsed"])
        self.assertTrue(proof["compiled"])
        self.assertFalse(proof["executed"])
        self.assertEqual(proof["functions"], ["install"])

    def test_syntax_proof_rejects_broken_source(self):
        with self.assertRaises(SyntaxError):
            L.syntax_proof("def install(:\n")
        with self.assertRaises(L.LarryRuntimeError):
            L.syntax_proof("   ")

    def test_syntax_proof_does_not_execute_side_effects(self):
        proof = L.syntax_proof("raise SystemExit('must not run')\n")
        self.assertTrue(proof["compiled"])
        self.assertFalse(proof["executed"])

    def test_module_does_not_write_runtime_or_weaken_guards(self):
        source = (PACKAGE_DIR / "larry_private_runtime.py").read_text()
        tree = ast.parse(source)
        imports = []
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imports.extend(alias.name for alias in node.names)
            elif isinstance(node, ast.ImportFrom):
                imports.append(node.module or "")
        for banned in ("torch", "numpy", "vllm_omni", "subprocess", "shutil"):
            for name in imports:
                self.assertFalse(name == banned or name.startswith(f"{banned}."), name)
        for banned in ("open(", "write_text(", "os.replace", "unlink("):
            self.assertNotIn(banned, source)
        # the existing half/finite guards must not be disabled from here
        self.assertNotIn("isfinite = None", source)
        self.assertNotIn("assert False", source)


if __name__ == "__main__":
    unittest.main()