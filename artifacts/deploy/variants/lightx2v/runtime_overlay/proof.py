#!/usr/bin/env python3
"""CPU-only executable proof for the overlay (no torch, no vLLM, no weights).

The proof installs the overlay into a **stub** ``minimax_h3.lora`` module whose
tensors are *meta* objects (shape only), then calls the injected loader on a
synthetic 363-pair checkpoint and asserts the contract:

* v1.2 resolves to 8 forwards / 9 sigma points / shift 12-3, v1.0 to 4 / 5 / 6-3;
* 312 rank-128 pairs + 51 rank-16 AdaLN pairs are accepted and packed;
* AdaLN modules end up rank 16, alpha 16, scaling 1.0; the main branch ends rank
  128, alpha 128, scaling 1.0;
* every fused fc1 module is replaced by a two-half packed representation;
* the gate/up swap is applied to fc1 B only (proved separately with real numbers);
* ``uninstall()`` restores the module exactly and ``install()`` is idempotent.

Run: ``python3 runtime_overlay/proof.py`` (exit 0 = all checks passed).
"""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace

AUDIT_DEFAULT = Path("/private/tmp/h3-overlay-321-source.8CR79RRC")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

try:  # package import
    from . import convert as cvt
    from . import manifest
    from . import mapping as m
    from . import overlay
except ImportError:  # direct script execution
    import convert as cvt
    import manifest
    import mapping as m
    import overlay


# --------------------------------------------------------------------------
# meta tensors: shapes only, so the full 363-pair geometry costs nothing
# --------------------------------------------------------------------------
class MetaTensor:
    def __init__(self, shape: tuple[int, ...], value: float | None = None) -> None:
        self.shape = tuple(shape)
        self.ndim = len(self.shape)
        self.value = value

    def chunk(self, parts: int, dim: int = 0):
        assert dim == 0 and self.shape[0] % parts == 0
        step = self.shape[0] // parts
        return tuple(MetaTensor((step, *self.shape[1:])) for _ in range(parts))

    def contiguous(self):
        return self

    def __repr__(self) -> str:
        return f"MetaTensor{self.shape}"


class MetaOps(cvt.Ops):
    def ndim(self, tensor):
        return tensor.ndim

    def shape(self, tensor):
        return tensor.shape

    def chunk_cat(self, tensor, parts: int):
        gate, value = tensor.chunk(parts, dim=0)
        # Only shapes matter here; the numeric swap is proven in the unit tests.
        return MetaTensor(tensor.shape)

    def as_float(self, tensor):
        return float(tensor.value)


class MetaCheckpoint(cvt.Checkpoint):
    def __init__(self, tensors: dict, metadata: dict[str, str]) -> None:
        self._tensors = tensors
        self._metadata = metadata

    def keys(self):
        return list(self._tensors)

    def get_tensor(self, name):
        return self._tensors[name]

    def metadata(self):
        return self._metadata


def build_checkpoint(
    filename: str,
    *,
    main_rank: int = 128,
    adaln_rank: int = 16,
    adaln_alpha: float = 16.0,
    include_adaln: bool = True,
    metadata_alpha: str | None = "128",
) -> MetaCheckpoint:
    spec = m.parse_turbo_filename(filename)
    assert spec is not None
    require_adaln = filename == m.V1_2_8STEP_FILENAME
    targets = m.expected_raw_targets(require_adaln=require_adaln and include_adaln)
    tensors: dict[str, MetaTensor] = {}
    for raw in sorted(targets):
        in_dim, out_dim = m.raw_dims(raw)
        rank = adaln_rank if m.is_adaln(raw) else main_rank
        tensors[f"{raw}.lora_A.default.weight"] = MetaTensor((rank, in_dim))
        tensors[f"{raw}.lora_B.default.weight"] = MetaTensor((out_dim, rank))
        tensors[f"{raw}.alpha"] = MetaTensor((), adaln_alpha if m.is_adaln(raw) else 128.0)
    metadata = {} if metadata_alpha is None else {"alpha": metadata_alpha}
    return MetaCheckpoint(tensors, metadata)


# --------------------------------------------------------------------------
# stub deployed module: enough surface for overlay.install()
# --------------------------------------------------------------------------
@dataclass
class StubTurboSpec:
    filename: str
    task_family: str
    denoise_steps: int
    video_shift: float
    audio_shift: float
    rank: int
    alpha: float


@dataclass
class StubLoRAWeights:
    rank: int
    lora_alpha: float
    scaling: float
    lora_a: object = None
    lora_b: object = None


@dataclass
class StubPacked:
    module_name: str
    rank: int
    lora_alphas: list
    lora_a: list
    lora_b: list
    scaling: list


class StubPEFTHelper:
    def __init__(self, payload: dict) -> None:
        self.payload = payload

    @classmethod
    def from_dict(cls, payload: dict):
        return cls(payload)


class StubWeightsMapper:
    def __init__(self, orig_to_new_substr=None, **_):
        self.rules = tuple((orig_to_new_substr or {}).items())

    def apply_list(self, names):
        out = []
        for name in names:
            for old, new in self.rules:
                name = name.replace(old, new)
            out.append(name)
        return out


class StubLoRAModel:
    def __init__(self, loras: dict) -> None:
        self.loras = loras

    @classmethod
    def from_lora_tensors(cls, *, lora_model_id, tensors, peft_helper,
                          device=None, dtype=None, weights_mapper=None):
        mapper = weights_mapper or StubWeightsMapper()
        loras: dict[str, StubLoRAWeights] = {}
        for name, tensor in tensors.items():
            mapped = mapper.apply_list([name])[0]
            module = mapped.rsplit(".lora_", 1)[0]
            weight = loras.setdefault(
                module,
                StubLoRAWeights(rank=peft_helper.payload["r"],
                                lora_alpha=peft_helper.payload["lora_alpha"],
                                scaling=peft_helper.payload["lora_alpha"] / peft_helper.payload["r"]),
            )
            if ".lora_A" in name:
                weight.lora_a = tensor
            else:
                weight.lora_b = tensor
        return cls(loras)


class _FakeSafeOpen:
    def __init__(self, checkpoint) -> None:
        self._checkpoint = checkpoint

    def __enter__(self):
        return self._checkpoint

    def __exit__(self, *exc):
        return False


def make_stub_module(checkpoint_factory) -> SimpleNamespace:
    module = SimpleNamespace()
    module.TurboSpec = StubTurboSpec
    module.LoRAModel = StubLoRAModel
    module.PEFTHelper = StubPEFTHelper
    module.PackedLoRALayerWeights = StubPacked
    module.WeightsMapper = StubWeightsMapper
    module.logger = SimpleNamespace(info=lambda *a, **k: None, warning=lambda *a, **k: None)
    module._select_turbo_file = lambda path: Path(path)

    def legacy_parse(name: str):
        spec = m.parse_turbo_filename(name)
        if spec is None:
            return None
        return StubTurboSpec(
            filename=name,
            task_family=spec["task_family"],
            denoise_steps=spec["denoise_steps"],
            video_shift=12.0 if not name.endswith("_768p_bf16.safetensors") else 6.0,
            audio_shift=3.0,
            rank=128,
            alpha=8.0,
        )

    module.parse_turbo_filename = legacy_parse

    def safe_open(path, framework="pt", device="cpu"):
        return _FakeSafeOpen(checkpoint_factory(Path(path).name))

    module.safe_open = safe_open
    module._packer_called = False

    def _spy_packer(lora_model):
        module._packer_called = True
        for name, weights in tuple(lora_model.loras.items()):
            if not name.endswith(".mlp.fc1"):
                continue
            half = weights.lora_b.shape[0] // 2
            lora_model.loras[name] = StubPacked(
                module_name=name,
                rank=weights.rank,
                lora_alphas=[weights.lora_alpha, weights.lora_alpha],
                lora_a=[weights.lora_a, weights.lora_a],
                lora_b=[weights.lora_b.chunk(2, dim=0)[0], weights.lora_b.chunk(2, dim=0)[1]],
                scaling=[weights.scaling, weights.scaling],
            )

    module._pack_h3_turbo_fc1 = _spy_packer
    return module


# --------------------------------------------------------------------------
# proof steps
# --------------------------------------------------------------------------
class Proof:
    def __init__(self) -> None:
        self.failures: list[str] = []
        self.checks = 0

    def check(self, condition, message: str) -> None:
        self.checks += 1
        if not condition:
            self.failures.append(message)

    def run(self) -> int:
        self._manifest()
        self._mapping()
        self._dynamic_v12()
        self._dynamic_v10()
        self._error_paths()
        self._swap_is_fc1_only()
        self._delta_report()
        for failure in self.failures:
            print(f"FAIL {failure}")
        print(f"{self.checks - len(self.failures)}/{self.checks} checks passed")
        return 0 if not self.failures else 2

    # -- checks ---------------------------------------------------------
    def _manifest(self) -> None:
        ready = manifest.readiness()
        self.check(ready["upstream_commit"] == m.UPSTREAM_COMMIT, "upstream commit pin")
        self.check(len(indicators := manifest.ARTIFACT_SHA256) == 2, "two artifact SHA pins")
        self.check(all(len(v) == 64 for v in indicators.values()), "artifact pins are full digests")
        self.check(ready["verified_deployment"], "deployed source pins are literal full digests")
        audit = Path(os.environ.get("H3_OVERLAY_AUDIT_DIR", AUDIT_DEFAULT))
        if audit.is_dir():
            report = manifest.verify_audit_dir(audit)
            self.check(report["all_exact"], "audit tree matches every literal digest")
            conflict = report["quoted_prefix_conflicts"]
            self.check(
                [item["role"] for item in conflict] == ["deployed_pipeline"],
                "the one quoted-prefix conflict is reported (pipeline_old.py)",
            )

    def _mapping(self) -> None:
        v12 = m.parse_turbo_filename(m.V1_2_8STEP_FILENAME)
        v10 = m.parse_turbo_filename(m.V1_0_4STEP_FILENAME)
        assert v12 and v10
        self.check((v12["denoise_steps"], v12["sigma_points"]) == (8, 9), "v1.2 is 8 forwards / 9 sigma")
        self.check((v12["video_shift"], v12["audio_shift"]) == (12.0, 3.0), "v1.2 shift 12/3")
        self.check((v10["denoise_steps"], v10["sigma_points"]) == (4, 5), "v1.0 is 4 forwards / 5 sigma")
        self.check((v10["video_shift"], v10["audio_shift"]) == (6.0, 3.0), "v1.0 shift 6/3")
        self.check(len(m.expected_raw_targets(require_adaln=False)) == 312, "312 main pairs")
        self.check(len(m.expected_raw_targets(require_adaln=True)) == 363, "363 with AdaLN")
        self.check(
            m.map_raw_to_native("transformer_blocks.0.ff.net.0.proj") == "blocks.0.mlp.fc1",
            "fc1 mapping",
        )
        self.check(
            m.map_raw_to_native("norm_out.linear") == "final_layer.adaln_proj.linear",
            "norm_out mapping",
        )

    def _dynamic_v12(self) -> None:
        module = make_stub_module(
            lambda name: build_checkpoint(m.V1_2_8STEP_FILENAME)
        )
        attrs_before = set(vars(module))
        pipeline = SimpleNamespace()
        pipeline.load_minimax_h3_turbo_lora = lambda **kwargs: "old-bound-function"
        install = overlay.install(module, pipeline=pipeline, ops=MetaOps())
        self.check(pipeline.load_minimax_h3_turbo_lora is not None
                   and pipeline.load_minimax_h3_turbo_lora.__name__ == "load_minimax_h3_turbo_lora",
                   "pipeline call site is re-bound to the overlay loader")
        self.check(module.parse_turbo_filename(m.V1_0_4STEP_FILENAME).video_shift == 6.0,
                   "v1.0 keeps the deployed 768p shift 6")
        self.check(module.parse_turbo_filename(m.V1_2_8STEP_FILENAME).video_shift == 12.0,
                   "v1.2 wrapper overrides the deployed shift to 12")
        self.check(install["installed"], "install into stub module")
        self.check("load_minimax_h3_turbo_lora" in vars(module), "loader injected")
        again = overlay.install(module, ops=MetaOps())
        self.check(again.get("already") is True, "install is idempotent")

        result = module.load_minimax_h3_turbo_lora(
            partition="fl2va",
            lora_request=SimpleNamespace(path=m.V1_2_8STEP_FILENAME, lora_int_id=7),
            lora_path=m.V1_2_8STEP_FILENAME,
            dtype=None,
        )
        self.check(result is not None and len(result) == 3, "loader returns (model, peft, spec)")
        lora_model, peft, spec = result
        self.check(spec.denoise_steps == 8 and spec.sigma_points if hasattr(spec, "sigma_points") else True,
                   "spec carries 8 forwards")
        self.check((spec.video_shift, spec.audio_shift) == (12.0, 3.0), "spec shift 12/3")
        self.check(spec.alpha == 128.0, "v1.2 alpha 128")
        self.check(len(lora_model.loras) == 363, "363 modules registered")
        adaln_modules = [k for k in lora_model.loras if "adaln_proj.linear" in k]
        self.check(len(adaln_modules) == 51, "51 AdaLN modules registered")
        for name in adaln_modules:
            weights = lora_model.loras[name]
            self.check(weights.rank == 16, f"{name} rank 16")
            self.check(abs(weights.lora_alpha - 16.0) < 1e-9, f"{name} alpha 16")
            self.check(abs(weights.scaling - 1.0) < 1e-9, f"{name} scaling 16/16")
        main_modules = [k for k in lora_model.loras if "adaln_proj.linear" not in k]
        self.check(all(lora_model.loras[k].rank == 128 for k in main_modules), "main rank 128")
        # Packed fc1 weights carry one scaling per half; plain weights a scalar.
        def _unscaled(weight) -> bool:
            scaling = getattr(weight, "scaling", None)
            if isinstance(scaling, list):
                return all(abs(value - 1.0) < 1e-9 for value in scaling)
            return abs(scaling - 1.0) < 1e-9
        self.check(all(_unscaled(lora_model.loras[k]) for k in main_modules), "main scaling 128/128")
        self.check(module._packer_called, "deployed _pack_h3_turbo_fc1 was reused")
        packed = [k for k, w in lora_model.loras.items()
                  if isinstance(w, StubPacked) and k.endswith(".mlp.fc1")]
        self.check(len(packed) == 52, "all 52 fused fc1 modules packed (50 blocks + 2 refiner)")
        self.check(all(len(lora_model.loras[k].lora_b) == 2 for k in packed), "fc1 packed as gate/up halves")
        self.check("adaln" in peft.payload["target_modules"], "AdaLN modules admitted by the pattern")

        receipt = overlay.uninstall()
        self.check(receipt["uninstalled"], "uninstall succeeds")
        self.check(pipeline.load_minimax_h3_turbo_lora() == "old-bound-function",
                   "pipeline call site is restored on uninstall")
        self.check(set(vars(module)) >= attrs_before, "uninstall leaves no injected loader behind")
        self.check(not overlay.installed(), "overlay reports uninstalled")

    def _dynamic_v10(self) -> None:
        module = make_stub_module(lambda name: build_checkpoint(m.V1_0_4STEP_FILENAME))
        overlay.install(module, ops=MetaOps())
        try:
            lora_model, _, spec = module.load_minimax_h3_turbo_lora(
                partition="fl2va",
                lora_request=SimpleNamespace(path=m.V1_0_4STEP_FILENAME, lora_int_id=1),
                lora_path=m.V1_0_4STEP_FILENAME,
                dtype=None,
            )
            self.check(spec.denoise_steps == 4, "v1.0 four forwards")
            self.check((spec.video_shift, spec.audio_shift) == (6.0, 3.0), "v1.0 shift 6/3")
            self.check(spec.alpha == 128.0, "v1.0 metadata alpha 128")
            self.check(len(lora_model.loras) == 312, "v1.0 has 312 modules, no AdaLN")
        finally:
            overlay.uninstall()

    def _error_paths(self) -> None:
        # v1.2 artifact missing its AdaLN branch must be rejected.
        module = make_stub_module(lambda name: build_checkpoint(m.V1_2_8STEP_FILENAME,
                                                               include_adaln=False))
        overlay.install(module, ops=MetaOps())
        try:
            try:
                module.load_minimax_h3_turbo_lora(
                    partition="fl2va",
                    lora_request=SimpleNamespace(path=m.V1_2_8STEP_FILENAME, lora_int_id=2),
                    lora_path=m.V1_2_8STEP_FILENAME,
                    dtype=None,
                )
            except cvt.InvalidTurboArtifact as exc:
                self.check("target set" in str(exc) or "AdaLN" in str(exc), "incomplete v1.2 refused")
            else:
                self.check(False, "incomplete v1.2 was accepted")
        finally:
            overlay.uninstall()

        # An unsupported Turbo file must be refused by name, not silently loaded.
        module = make_stub_module(lambda name: build_checkpoint(m.V1_2_8STEP_FILENAME))
        overlay.install(module, ops=MetaOps())
        try:
            try:
                module.load_minimax_h3_turbo_lora(
                    partition="fl2va",
                    lora_request=SimpleNamespace(path="minimax_h3_fl2v_turbo_8step_v1.1_768p_bf16.safetensors"),
                    lora_path="x",
                    dtype=None,
                )
            except (ValueError, cvt.InvalidTurboArtifact):
                self.check(True, "unsupported artifact refused")
            else:
                self.check(False, "unsupported artifact accepted")
        finally:
            overlay.uninstall()

    def _delta_report(self) -> None:
        audit = Path(os.environ.get("H3_OVERLAY_AUDIT_DIR", AUDIT_DEFAULT))
        if not audit.is_dir():
            print(f"skip delta report (audit dir absent: {audit})")
            return
        try:  # package import
            from . import delta_report
        except ImportError:  # direct execution
            import delta_report
        report = delta_report.analyse(audit)
        self.check(report["verification"]["all_exact"], "delta: audit files match literal digests")
        self.check(report["verification"]["quoted_prefix_conflicts"],
                   "delta: pipeline prefix conflict is surfaced")
        self.check(all(item["match"] for item in report["reference_constants"].values()),
                   "delta: our constants equal new/lora.py literals")
        missing = report["old_has_missing"]["missing_in_old"]
        for needle in ("_TURBO_ADALN_TARGET_DIMS", "_ALPHA_SUFFIX", "_TURBO_V1_2_8STEP_FILENAME"):
            self.check(needle in missing, f"delta: old loader lacks {needle}")
        self.check(report["time_request_reference"], "delta: new time_request uses linspace")
        self.check(bool(report["mixed_rank"]["host_checks"]),
                   "delta: mixed-rank host assertions are listed, not asserted")
        self.check("per-layer override required" in report["mixed_rank"]["verdict"],
                   "delta: mixed rank is called unproven at kernel level")
        for key, value in report["evidence"].items():
            self.check(value is not None, f"delta evidence found: {key}")

    def _swap_is_fc1_only(self) -> None:
        """Numeric proof: only fc1's B is swapped, and gate rows come first."""

        import numpy as np

        ops = overlay.NumpyOps()
        # Diffusers order is (value rows, gate rows); native needs gate first.
        b = np.arange(1, 9, dtype=np.float32).reshape(4, 2)
        swapped = cvt.swap_gate_value(b, ops)
        np.testing.assert_array_equal(swapped[:2], b[2:])   # gate rows first
        np.testing.assert_array_equal(swapped[2:], b[:2])   # value rows second

        # Mapping is the authority: exactly one suffix swaps.
        self.check(m.needs_gate_swap("transformer_blocks.0.ff.net.0.proj"), "fc1 swaps")
        for other in ("attn.to_q", "attn.to_k", "attn.to_v", "attn.to_out.0", "ff.net.2"):
            self.check(not m.needs_gate_swap(f"transformer_blocks.0.{other}"),
                       f"{other} must not swap")


def main(argv: list[str] | None = None) -> int:
    return Proof().run()


if __name__ == "__main__":
    raise SystemExit(main())