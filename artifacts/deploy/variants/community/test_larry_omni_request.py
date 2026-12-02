"""Tests for the Larry private-Omni lifecycle contract.

Torch- and device-free: the installer, model and branch are fakes, so what is
proven is the *contract* — the pinned spec, the 259-projection precondition, the
TP8 plan, the independent-seed arms, the refusal of Pika/Turbo/Euler wiring, and
that the readiness report never claims a measured device result.
"""

from __future__ import annotations

import ast
import errno
import hashlib
import json
from pathlib import Path
import sys
import unittest
from dataclasses import dataclass, field
from http import HTTPStatus
from tempfile import TemporaryDirectory
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock, patch

PACKAGE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(PACKAGE_DIR))

import community_contract as CC  # noqa: E402
import larry_omni_request as L  # noqa: E402
import larry_worker_hook as W  # noqa: E402

TARGETS = sorted(key[: -len(".weight")] for key in CC.adapter_pairs())


# --------------------------------------------------------------------- fakes
@dataclass
class FakeForward:
    """Callable that records it was invoked."""

    def __call__(self, value):
        return ("fwd", value)


@dataclass
class FakePlan:
    module: str
    rank: int = 64
    role: str = "row"


@dataclass
class FakeModule:
    forward: object = field(default_factory=FakeForward)


@dataclass
class FakeArch:
    pdd_steps: int = 0


@dataclass
class FakeModel:
    arch: FakeArch = field(default_factory=FakeArch)
    use_adaln_curves: bool = False
    modules: dict = field(default_factory=dict)

    def get_submodule(self, name):
        if name not in self.modules:
            raise AttributeError(name)
        return self.modules[name]


@dataclass
class FakeBinding:
    plan: FakePlan
    module: object


@dataclass
class FakeInstallation:
    bindings: list
    receipt: dict
    restored: bool = False

    def restore(self):
        self.restored = True
        return {"restored": True}


def fake_model(*, targets=TARGETS, **overrides):
    modules = {name: FakeModule() for name in targets}
    model = FakeModel(modules=modules, **overrides)
    return model


def fake_installer(*, drop: int = 0):
    """An installer that binds the pinned targets, minus ``drop``."""

    def _install(model, artifact, *, tp, alias, precision, acknowledge_fp16_candidate):
        bound = [FakeBinding(FakePlan(name), model.modules[name]) for name in TARGETS[: len(TARGETS) - drop]]
        return FakeInstallation(
            bindings=bound,
            receipt={"alias": alias, "projection_count": len(bound), "precision": precision},
        )

    return _install


def good_tp_receipt():
    return {
        "ranks": list(range(8)),
        "islands": [[0, 1, 2, 3], [4, 5, 6, 7]],
        "measured_rank_local": True,
    }


PINNED = {"checked": True, "pins": {"transformer": "0" * 64, "branch": "1" * 64}}


def install(**overrides):
    kwargs = dict(
        model=fake_model(),
        artifact="private-artifact",
        tp="tp8",
        tp_receipt=good_tp_receipt(),
        acknowledge_fp16_candidate=True,
        installer=fake_installer(),
        source_pin=PINNED,
    )
    kwargs.update(overrides)
    return L.install_at_startup(**kwargs)


# ---------------------------------------------------------------------- spec
class SpecTests(unittest.TestCase):
    def test_default_spec_is_the_pinned_candidate(self):
        spec = L.LarryServiceSpec().validate()
        self.assertEqual(spec.alias, CC.LARRY.alias)
        self.assertEqual(spec.served_name, CC.LARRY.alias)
        self.assertEqual((spec.partition, spec.task), ("FL2VA", "t2va"))
        self.assertEqual((spec.steps, spec.video_shift, spec.audio_shift), (6, 12.0, 3.0))
        self.assertEqual(spec.tp_size, 8)
        self.assertEqual(spec.port, L.PORT)

    def test_refuses_other_release(self):
        with self.assertRaises(L.LarryLifecycleError):
            L.LarryServiceSpec(alias="minimax-h3-singularity-v2-ref2va").validate()

    def test_refuses_non_six_step_or_shift(self):
        for overrides in ({"steps": 4}, {"steps": 8}, {"video_shift": 6.0}, {"audio_shift": 1.0}):
            with self.assertRaises(L.LarryLifecycleError):
                L.LarryServiceSpec(**overrides).validate()

    def test_refuses_conditional_task(self):
        for task in ("fl2va", "ref2va", "i2va"):
            with self.assertRaises(L.LarryLifecycleError):
                L.LarryServiceSpec(task=task).validate()

    def test_refuses_wrong_tp_or_port(self):
        with self.assertRaises(L.LarryLifecycleError):
            L.LarryServiceSpec(tp_size=4).validate()
        with self.assertRaises(L.LarryLifecycleError):
            L.LarryServiceSpec(port=9000).validate()

    def test_refuses_non_candidate_precision_lane(self):
        with self.assertRaises(L.LarryLifecycleError):
            L.LarryServiceSpec(precision="bf16-reference").validate()

    def test_summary_names_the_sampler_not_euler_or_turbo(self):
        summary = L.LarryServiceSpec().validate().summary()
        self.assertEqual(summary["sampler"], "larry-standalone-dual-clock-euler")
        text = json.dumps(summary).lower()
        for banned in ("turbo", "flashgen", "pika", "renoise", "student"):
            self.assertNotIn(banned, text)


class RefusalTests(unittest.TestCase):
    def test_requires_the_launcher_switch(self):
        with self.assertRaises(L.LarryLifecycleError):
            L.refuse_other_families({})
        L.refuse_other_families({L.ENV_ENABLE: "1"})

    def test_refuses_other_candidate_wiring(self):
        for env in (
            {"H3_VARIANT_ID": "minimax-h3-turbo-fl2va-4-v10"},
            {"H3_VARIANT_ADAPTER": "/x"},
            {"TURBO_ADAPTER": "/x"},
            {"PIKA_RPC_TIMEOUT_S": "2300"},
            {"H3_PIKA_NATIVE_SIXSTEP": "1"},
        ):
            with self.assertRaises(L.LarryLifecycleError):
                L.refuse_other_families({L.ENV_ENABLE: "1", **env})

    def test_refused_families_are_named(self):
        self.assertIn("pika", L.REFUSED_FAMILIES)
        self.assertIn("turbo", L.REFUSED_FAMILIES)
        self.assertIn("euler", L.REFUSED_FAMILIES)


# ----------------------------------------------------------- startup binding
class StartupBindingTests(unittest.TestCase):
    def test_installs_exactly_259_and_returns_ready(self):
        binding = install()
        self.assertTrue(binding.ready)
        self.assertEqual(len(binding.installation.bindings), 259)
        self.assertEqual(set(binding.targets), set(TARGETS))

    def test_refuses_without_fp16_acknowledgement(self):
        with self.assertRaises(L.LarryLifecycleError):
            install(acknowledge_fp16_candidate=False)

    def test_refuses_missing_projection_target(self):
        model = fake_model(targets=TARGETS[:-1])
        with self.assertRaises(L.LarryLifecycleError):
            install(model=model)

    def test_refuses_unverifiable_native_source_pin(self):
        with self.assertRaises(L.LarryLifecycleError):
            install(source_pin={"checked": False, "reason": "fake class"})
        with self.assertRaises(L.LarryLifecycleError):
            install(source_pin=None)

    def test_refuses_short_or_wrong_projection_set(self):
        with self.assertRaises(L.LarryLifecycleError):
            install(installer=fake_installer(drop=1))

    def test_refuses_bad_installer_receipt(self):
        def bad_installer(model, artifact, *, tp, alias, precision, acknowledge_fp16_candidate):
            bound = [FakeBinding(FakePlan(name), model.modules[name]) for name in TARGETS]
            return FakeInstallation(bindings=bound, receipt={"alias": "other", "projection_count": 259, "precision": precision})

        with self.assertRaises(L.LarryLifecycleError):
            install(installer=bad_installer)

    def test_refuses_pdd_or_curve_base(self):
        with self.assertRaises(L.LarryLifecycleError):
            install(model=fake_model(arch=FakeArch(pdd_steps=4)))
        with self.assertRaises(L.LarryLifecycleError):
            install(model=fake_model(use_adaln_curves=True))

    def test_installer_is_not_called_after_a_refusal(self):
        called = []

        def watching_installer(*args, **kwargs):
            called.append(True)
            raise AssertionError("installer must not run")

        with self.assertRaises(L.LarryLifecycleError):
            install(installer=watching_installer, acknowledge_fp16_candidate=False)
        self.assertEqual(called, [])

    def test_summary_does_not_claim_device_success(self):
        summary = install().summary()
        text = json.dumps(summary).lower()
        self.assertIn("ready", summary)
        for banned in ('"device_verified": true', '"av_verified": true', '"service_verified": true'):
            self.assertNotIn(banned, text)


class TP8PlanTests(unittest.TestCase):
    def test_accepts_the_two_island_plan(self):
        plan = L.tp8_plan(good_tp_receipt())
        self.assertEqual(plan["tp_size"], 8)
        self.assertEqual(plan["islands"], [[0, 1, 2, 3], [4, 5, 6, 7]])

    def test_refuses_wrong_ranks_islands_or_unmeasured(self):
        with self.assertRaises(L.LarryLifecycleError):
            L.tp8_plan({"ranks": [0, 1, 2], "islands": [[0, 1], [2]], "measured_rank_local": True})
        with self.assertRaises(L.LarryLifecycleError):
            L.tp8_plan({"ranks": list(range(8)), "islands": [[0, 1, 2, 3], [4, 5, 6]], "measured_rank_local": True})
        with self.assertRaises(L.LarryLifecycleError):
            L.tp8_plan({"ranks": list(range(8)), "islands": [[0, 1, 2, 3], [4, 5, 6, 7]], "measured_rank_local": False})
        with self.assertRaises(L.LarryLifecycleError):
            L.tp8_plan(None)


# -------------------------------------------------------------- request arms
class RequestArmsTests(unittest.TestCase):
    def test_independent_seeds(self):
        arms = L.request_arms(seed=1234)
        self.assertEqual((arms.video_seed, arms.audio_seed), (1234, 1235))
        self.assertNotEqual(arms.video_seed, arms.audio_seed)

    def test_six_steps_and_bridge_scheduler(self):
        arms = L.request_arms(seed=7)
        self.assertEqual(arms.request.evaluations, 6)
        self.assertEqual(arms.request.scheduler, "larry-standalone-dual-clock-euler")
        self.assertFalse(arms.request.anchor_evidence)

    def test_refuses_conditional_task_spec(self):
        with self.assertRaises(L.LarryLifecycleError):
            L.request_arms(seed=1, spec=L.LarryServiceSpec(task="fl2va"))

    def test_refuses_negative_seed(self):
        with self.assertRaises(ValueError):
            L.request_arms(seed=-1)

    def test_summary_reports_seed_and_scheduler(self):
        summary = L.request_arms(seed=99).summary()
        self.assertEqual(summary["video_seed"], 99)
        self.assertEqual(summary["audio_seed"], 100)
        self.assertEqual(summary["evaluations"], 6)


@dataclass
class FakeBranch:
    """The pinned branch attribute surface, for arms_from_native_branch."""

    seq_len: int = 6
    used_len: int = 6
    text_pos_dev: object = None
    img_pos: object = None
    audio_pos: object = None
    update_mask: object = None
    audio_update_mask: object = None
    token_tags_dev: object = None


@dataclass
class Seq:
    values: tuple

    def detach(self):
        return self

    def cpu(self):
        return self

    def reshape(self, *_):
        return self

    def tolist(self):
        return list(self.values)


class SeqOps:
    def sequence(self, tensor):
        # Preserve the element type: masks must stay exact booleans for the
        # native layout validator, positions/tags stay integers.
        return tuple(tensor.values)


def t2va_branch():
    return FakeBranch(
        seq_len=6,
        used_len=6,
        text_pos_dev=Seq((0, 1)),
        img_pos=Seq((2, 3)),
        audio_pos=Seq((4, 5)),
        update_mask=Seq((True, True)),
        audio_update_mask=Seq((True, True)),
        token_tags_dev=Seq((1, 1, 0, 0, 2, 2)),
    )


class NativeArmsTests(unittest.TestCase):
    def test_reads_the_real_branch_surface(self):
        arms, layout, fingerprint = L.arms_from_native_branch(t2va_branch(), seed=5, ops=SeqOps())
        self.assertEqual(layout.video_positions, (2, 3))
        self.assertEqual(layout.audio_positions, (4, 5))
        self.assertEqual(fingerprint.used_len, 6)
        self.assertEqual((arms.video_seed, arms.audio_seed), (5, 6))

    def test_refuses_a_branch_missing_the_surface(self):
        with self.assertRaises(Exception):
            L.arms_from_native_branch(object(), seed=5, ops=SeqOps())

    def test_refuses_an_anchor_layout_for_t2va(self):
        branch = t2va_branch()
        branch.update_mask = Seq((False, True))
        with self.assertRaises(ValueError):
            L.arms_from_native_branch(branch, seed=5, ops=SeqOps())


# ------------------------------------------------------------------ readiness
class ReadinessTests(unittest.TestCase):
    def test_report_names_gaps_and_claims_nothing(self):
        report = L.readiness_report()
        self.assertFalse(report["device_verified"])
        self.assertFalse(report["av_verified"])
        self.assertFalse(report["service_verified"])
        self.assertFalse(report["precision_claimed"])
        self.assertGreaterEqual(len(report["gaps"]), 5)
        text = " ".join(report["gaps"]).lower()
        for topic in ("device", "video", "tp8", "fp16", "rng"):
            self.assertIn(topic, text)

    def test_scope_is_native_six_step_not_pika_or_turbo(self):
        self.assertEqual(L.SCOPE, "private_larry_v4_fl2va_base_t2va_six_step_native")

    def test_module_imports_no_torch_npu_or_network(self):
        tree = ast.parse((PACKAGE_DIR / "larry_omni_request.py").read_text())
        imported = []
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imported.extend(alias.name for alias in node.names)
            elif isinstance(node, ast.ImportFrom):
                imported.append(node.module or "")
        for banned in ("torch", "torch_npu", "numpy", "socket", "subprocess", "requests", "paramiko"):
            for name in imported:
                self.assertFalse(name == banned or name.startswith(f"{banned}."), name)


class CliTests(unittest.TestCase):
    def test_plan_prints_spec_and_readiness(self):
        import contextlib
        import io

        buffer = io.StringIO()
        with contextlib.redirect_stdout(buffer):
            code = L._cli(["--plan"])
        self.assertEqual(code, 0)
        payload = json.loads(buffer.getvalue())
        self.assertEqual(payload["spec"]["steps"], 6)
        self.assertFalse(payload["readiness"]["device_verified"])

    def test_check_validates_the_spec_without_a_device(self):
        import contextlib
        import io

        buffer = io.StringIO()
        with contextlib.redirect_stdout(buffer):
            code = L._cli(["--check"])
        self.assertEqual(code, 0)
        self.assertTrue(json.loads(buffer.getvalue())["ok"])

    def test_gaps_only(self):
        import contextlib
        import io

        buffer = io.StringIO()
        with contextlib.redirect_stdout(buffer):
            code = L._cli(["--gaps"])
        self.assertEqual(code, 0)
        self.assertEqual(len(json.loads(buffer.getvalue())["gaps"]), len(L.READINESS_GAPS))

    def test_unknown_command_exits_2(self):
        import contextlib
        import io

        buffer = io.StringIO()
        with contextlib.redirect_stderr(buffer):
            self.assertEqual(L._cli(["--bogus"]), 2)


class RecoveryAdmissionTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory())).resolve()
        self.run = self.root / 'fresh-run'
        self.proc = self.root / 'proc'
        self.old = self.root / 'prior-run'
        self.control = self.root / 'prior-control'
        for path in (self.run, self.proc, self.old, self.control):
            path.mkdir(mode=0o700)

    @staticmethod
    def write_json(path, record):
        path.write_text(json.dumps(record))
        path.chmod(0o600)

    def rank(self, rank, *, pid=None, **fields):
        pid = 100 + rank if pid is None else pid
        proc = self.proc / str(pid)
        if not proc.exists():
            proc.mkdir()
            (proc / 'cwd').symlink_to(self.run, target_is_directory=True)
        record = {'scope': W.RANK_SCOPE, 'rank': rank, 'pid': pid, 'projections': 259, 'cache_scopes': 52,
                  'tp_ranks': list(range(8)), 'av_verified': False,
                  'assets': {'alias': CC.LARRY.alias, 'artifact_sha256': CC.LARRY.sha256,
                             'projection_count': 259, 'precision': 'fp16-candidate', 'tp_rank': rank,
                             'runtime_cpu_weight_offload': False}}
        self.write_json(self.run / f'larry-ready-rank{rank}.json', record | fields)

    def test_requires_all_eight_live_ranks_and_matching_release(self):
        for rank in range(7):
            self.rank(rank)
        with self.assertRaisesRegex(ValueError, 'exactly one receipt per TP rank'):
            W.require_ready_ranks(self.run, self.proc)
        self.rank(7)
        W.require_ready_ranks(self.run, self.proc)
        self.rank(7, pid=100)
        with self.assertRaisesRegex(ValueError, 'distinct live worker'):
            W.require_ready_ranks(self.run, self.proc)
        self.rank(7, assets={})
        with self.assertRaisesRegex(ValueError, 'exact resident release'):
            W.require_ready_ranks(self.run, self.proc)
        self.rank(7, cache_scopes=51)
        with self.assertRaisesRegex(ValueError, 'expected topology or binding'):
            W.require_ready_ranks(self.run, self.proc)
        self.rank(7)
        (self.proc / '107' / 'cwd').rename(self.proc / '107' / 'exited')
        with self.assertRaises(FileNotFoundError):
            W.require_ready_ranks(self.run, self.proc)

    def test_prior_failure_and_cleanup_are_both_required(self):
        failure = self.old / 'smoke-receipt.json'
        self.write_json(failure, {'job_id': W.PRIOR_JOB, 'model': CC.LARRY.alias, 'ended': {'status': 'failed'}})
        sha = hashlib.sha256(failure.read_bytes()).hexdigest()
        cleanup = self.control / 'cleanup-r324.json'
        clean = {'scope': 'terminal_private_larry_clean', 'job_id': W.PRIOR_JOB, 'receipt_sha256': sha, 'ranks_verified': 8}
        self.write_json(cleanup, clean)
        with patch.object(W, 'PRIOR_FAILURE_SHA', sha), patch.object(W.socket, 'socket') as sock:
            probe = sock.return_value.__enter__.return_value
            probe.connect_ex.return_value = errno.ECONNREFUSED
            W.require_terminal_prior(self.old, self.control, self.proc)
            probe.connect_ex.assert_called_with((L.LOOPBACK, W.PRIOR_PORT))
            for rc in (0, errno.ETIMEDOUT):
                probe.connect_ex.return_value = rc
                with self.assertRaisesRegex(ValueError, 'could not confirm prior Larry loopback'):
                    W.require_terminal_prior(self.old, self.control, self.proc)
            proc = self.proc / '100'
            proc.mkdir()
            (proc / 'cwd').symlink_to(self.old, target_is_directory=True)
            with self.assertRaisesRegex(ValueError, 'workers still live'):
                W.require_terminal_prior(self.old, self.control, self.proc)
            self.write_json(cleanup, clean | {'ranks_verified': 7})
            with self.assertRaisesRegex(ValueError, 'cleanup receipt'):
                W.require_terminal_prior(self.old, self.control, self.proc)
            failure.write_text('drift')
            with self.assertRaisesRegex(ValueError, 'immutable source mismatch'):
                W.require_terminal_prior(self.old, self.control, self.proc)


class FormAdmissionError(Exception):
    def __init__(self, *, status_code, detail):
        super().__init__(detail)
        self.status_code = status_code


class FormAdmissionTests(unittest.TestCase):
    """Execute the exact insertion only, with parsed form locals and no live worker."""

    @classmethod
    def setUpClass(cls):
        guard_sha = hashlib.sha256(W.FORM_PATCH.encode()).hexdigest()
        if guard_sha != "f9f5c53c7fcffd3d79ea6f1754abf298e8991df61f108f1c6d3016694a90a4e6":
            raise ValueError(f"Re-audit the pinned Larry form insertion: {guard_sha}")
        # input_references is a parser argument and the anchor reassigns it.
        # Give the wrapper that local parameter, rather than a module global.
        cls.insertion = compile("def guard(input_references):\n" + W.FORM_PATCH
                                + "    return input_references, input_reference_bytes\n",
                                "<exact Larry form insertion>", "exec")
        # Use only the pinned archived JSON helper for form semantics, not the
        # private whole helper file or any FastAPI/server startup.
        path = PACKAGE_DIR.parents[2] / "diagnostics/round49/source/helpers.py"
        source = path.read_bytes()
        if hashlib.sha256(source).hexdigest() != "d8a16ed63e424d01ae1ed61f5f648588325e5278d0fd1be86bda1281dfc43ba5":
            raise ValueError("Archived form JSON helper pin differs")
        parser = next(n for n in ast.parse(source, filename=str(path)).body
                      if isinstance(n, ast.FunctionDef) and n.name == "_parse_form_json")
        cls.json_parser = compile(ast.Module(body=[parser], type_ignores=[]), str(path), "exec")

    def setUp(self):
        self.values = dict.fromkeys((
            "_variant_id", "input_references", "input_reference", "control_reference", "control_type",
            "image_reference", "video_reference", "audio_reference", "source_video", "source_audio",
            "video_noise_mask", "audio_noise_mask", "lora", "negative_prompt", "guidance_scale_2",
            "true_cfg_scale", "boundary_ratio", "width", "height", "short_edge", "start_time_seconds",
            "sound_duration", "frame_interpolation_exp", "frame_interpolation_scale",
            "frame_interpolation_model_path", "enable_frame_interpolation",
        ))
        self.values.update(model=CC.LARRY.alias, num_inference_steps=6, flow_shift=12., guidance_scale=1.,
                           generate_sound=True, extra_params=json.dumps({"task": "t2va", "audio_flow_shift": 3}),
                           num_outputs_per_prompt=1, fps=24., num_frames=124, size="864x480",
                           seconds="5", quality="lossless")
        self.ready = Mock(name="stub_rank_readiness")

    def guard(self, *, enabled=True, **changes):
        env = {"H3_LARRY_OMNI_STARTUP": "1"} if enabled else {}
        namespace = dict(self.values, _variant_os=SimpleNamespace(environ=env),
                         HTTPException=FormAdmissionError, HTTPStatus=HTTPStatus, json=json)
        namespace.update(changes)
        exec(self.json_parser, namespace)
        exec(self.insertion, namespace)
        worker = ModuleType("larry_worker_hook")
        worker.require_ready_ranks = self.ready
        with patch.dict(sys.modules, {worker.__name__: worker}):
            return namespace["guard"](namespace["input_references"])

    def test_only_historical_864x480_124f_form_reaches_rank_readiness(self):
        for size in ("832x480", "864x480", "1344x768"):
            for seconds in ("5", "10"):
                for frames in (124, 243):
                    with self.subTest(size=size, seconds=seconds, frames=frames):
                        self.ready.reset_mock()
                        form = dict(size=size, seconds=seconds, num_frames=frames)
                        if (size, seconds, frames) == ("864x480", "5", 124):
                            self.assertEqual(self.guard(**form), ([], None))
                            self.ready.assert_called_once_with()
                        else:
                            with self.assertRaisesRegex(FormAdmissionError, "standalone T2VA-only") as rejected:
                                self.guard(**form)
                            self.assertEqual(rejected.exception.status_code, 422)
                            self.ready.assert_not_called()

    def test_exact_form_refuses_variant_references_and_recipe_drift(self):
        for changes in ({"_variant_id": "turbo"}, {"model": "minimax-h3"}, {"num_inference_steps": 4},
                        {"flow_shift": 3.}, {"extra_params": '{"task":"t2va","audio_flow_shift":12}'},
                        {"extra_params": '{"task":"fl2va","audio_flow_shift":3}'}, {"generate_sound": False},
                        {"fps": 30.}, {"width": 864, "height": 480}, {"input_references": [object()]},
                        {"lora": "extra-adapter"}):
            with self.subTest(changes=changes):
                with self.assertRaises(FormAdmissionError) as rejected:
                    self.guard(**changes)
                self.assertEqual(rejected.exception.status_code, 422)
        self.ready.assert_not_called()

    def test_readiness_failure_stays_closed_then_restores_stub(self):
        for failure in (OSError("missing rank receipt"), ValueError("rank census mismatch")):
            with self.subTest(failure=failure):
                self.ready.reset_mock(side_effect=True)
                self.ready.side_effect = failure
                with self.assertRaisesRegex(FormAdmissionError, "TP8 startup is not verified") as rejected:
                    self.guard()
                self.assertEqual(rejected.exception.status_code, 503)
                self.assertIs(rejected.exception.__cause__, failure)
                self.ready.assert_called_once_with()
        self.ready.reset_mock(side_effect=True)
        self.assertEqual(self.guard(), ([], None))
        self.ready.assert_called_once_with()

    def test_insertion_is_scoped_to_the_larry_startup_flag(self):
        self.assertEqual(self.guard(enabled=False, size="832x480"), ([], None))
        self.ready.assert_not_called()


class LauncherContractTests(unittest.TestCase):
    """The shell launcher must agree with the Python contract."""

    def setUp(self):
        path = PACKAGE_DIR.parents[3] / "runtime" / "serve_larry_variant.sh"
        if not path.is_file():
            self.skipTest("launcher not present")
        self.text = path.read_text()

    def test_launcher_is_larry_only(self):
        lowered = self.text.lower()
        self.assertIn("larry", lowered)
        self.assertIn(str(L.PORT), self.text)
        self.assertIn(L.EXPECTED_HOST, self.text)
        self.assertIn(CC.LARRY.sha256, self.text)

    def test_launcher_and_client_use_the_same_isolated_release(self):
        from runtime import smoke_h3_variant as smoke

        spec = L.LarryServiceSpec().validate()
        self.assertEqual((smoke.LARRY_ALIAS, smoke.LARRY_RECOVERY_PORT, smoke.LARRY_RECOVERY_RUN),
                         (spec.served_name, spec.port, W.RUN))
        self.assertNotEqual(spec.port, W.PRIOR_PORT)
        self.assertNotEqual(W.RUN, W.PRIOR_RUN)
        self.assertIn(f'served={spec.served_name}\n', self.text)
        self.assertIn(f'port={spec.port}\n', self.text)
        self.assertIn(f'run="$b/{W.RUN.name}"', self.text)
        self.assertIn(f'ctl="$b/{W.CONTROL.name}"', self.text)
        self.assertIn(f'rt="$b/{W.TARGET.name}"', self.text)
        self.assertIn('hook.require_terminal_prior()', self.text)
        steps, shift = smoke.PROFILES[smoke.LARRY_ALIAS]
        self.assertEqual((steps, shift), (L.STEPS, L.VIDEO_SHIFT))
        preflight = self.text.split("<<'PY'\n", 1)[1].split('\nPY\n', 1)[0]
        compile(preflight, 'Larry launcher preflight', 'exec')
        for name in W.CONTROL_MODULES:
            self.assertIn(repr(name), preflight)

    def test_launcher_refuses_other_candidates_and_requires_ack(self):
        self.assertIn("H3_ACK_LARRY_FP16_CANDIDATE", self.text)
        self.assertIn("H3_VARIANT_ADAPTER", self.text)
        self.assertIn("TURBO_ADAPTER", self.text)
        self.assertIn("six", self.text.lower())


if __name__ == "__main__":
    unittest.main()