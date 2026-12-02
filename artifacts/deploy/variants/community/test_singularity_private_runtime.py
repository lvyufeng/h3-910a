"""R323 exact-source patch, native form guard and real multipart shape tests."""
from __future__ import annotations
import ast
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
sys.path.insert(0, str(HERE))
import singularity_private_runtime as runtime

spec = importlib.util.spec_from_file_location("singularity_smoke", ROOT / "runtime/smoke_singularity_variant.py")
smoke = importlib.util.module_from_spec(spec); spec.loader.exec_module(smoke)

NATIVE = Path("/private/tmp/h3-overlay-321-source.8CR79RRC")


class HTTPError(Exception):
    def __init__(self, status_code, detail):
        self.status_code, self.detail = status_code, detail


def form_guard(values, env=None):
    # Compile the inserted statements alone, with native-parser argument locals;
    # no FastAPI, torch, remote source exec or actual server required.
    import textwrap
    source = "def guard():\n" + runtime.FORM_INSERT
    namespace = {"Path": Path, "HTTPException": HTTPError,
                 "_parse_form_json": lambda value, expected_type: json.loads(value)}
    namespace.update(values)
    exec(compile(source, "<exact native form insertion>", "exec"), namespace)
    with patch.dict("os.environ", {"H3_SINGULARITY_PROFILE": runtime.ALIAS} if env is None else env, clear=True):
        return namespace["guard"]()


def valid_form():
    result = {name: None for name in ("input_reference", "lora", "control_reference", "control_type", "image_reference",
        "video_reference", "audio_reference", "source_video", "source_audio", "video_noise_mask", "audio_noise_mask",
        "negative_prompt", "guidance_scale_2", "true_cfg_scale", "boundary_ratio", "enable_frame_interpolation",
        "width", "height", "short_edge", "aspect_ratio", "start_time_seconds", "sound_duration",
        "frame_interpolation_exp", "frame_interpolation_scale", "frame_interpolation_model_path")}
    result.update(model=runtime.ALIAS, num_inference_steps=50, flow_shift=12, guidance_scale=1,
        generate_sound=True, extra_params=json.dumps({"task": "ref2va", "audio_flow_shift": 3}),
        input_references=[SimpleNamespace(filename="ref.png")], num_outputs_per_prompt=1,
        num_frames=124, fps=24, size="832x480", seconds="5", quality="lossless")
    return result


class ExactPatchTests(unittest.TestCase):
    def test_exact_pinned_native_sources_and_compile(self):
        # These are the read-only source copies supplied by lead, not fetched.
        for name, local in ((runtime.HELPER, "video_helpers_437.py"), (runtime.PIPE, "pipeline_old.py")):
            path = NATIVE / local
            if not path.exists(): self.skipTest("lead source-only fixture not retained on this host")
            data = path.read_bytes()
            self.assertEqual(hashlib.sha256(data).hexdigest(), runtime.PINS[name])
            changed = runtime.patch_source(data, name)
            ast.parse(changed)
            self.assertNotEqual(changed, data)
            if name == runtime.PIPE:
                self.assertEqual(changed.decode().count("from singularity_compat.nan_compat_r126 import"), 1)
                self.assertIn("h3_singularity_stream_decode", changed.decode())
                self.assertIn("h3_singularity_native_request", changed.decode())
            else:
                self.assertIn("one inline input_references image", changed.decode())
                # Legacy Turbo gate is unchanged and independent.
                self.assertIn('if _variant_id:', changed.decode())
            with self.assertRaises(ValueError): runtime.patch_source(data + b"\n", name)

    def test_ref2va_inline_list_guard_only(self):
        valid = valid_form(); form_guard(valid)
        for changes in ({"model": "minimax-h3"}, {"num_inference_steps": 49}, {"num_inference_steps": 8},
                        {"extra_params": json.dumps({"task": "fl2va", "audio_flow_shift": 3})},
                        {"extra_params": json.dumps({"task": "ref2va", "audio_flow_shift": 3, "lora": "x"})},
                        {"input_references": []}, {"input_reference": object()}, {"generate_sound": False},
                        {"input_references": [SimpleNamespace(filename="x.mp4")]}, {"image_reference": "https://external"},
                        {"num_frames": 243, "seconds": "5"}, {"fps": 30}, {"lora": "adapter"},
                        {"num_outputs_per_prompt": 2}, {"negative_prompt": "CFG"}):
            with self.subTest(changes=changes), self.assertRaises(HTTPError) as error:
                form_guard({**valid, **changes})
            self.assertEqual(error.exception.status_code, 422)
        with self.assertRaises(HTTPError):
            form_guard(valid, {"H3_SINGULARITY_PROFILE": runtime.ALIAS, "H3_VARIANT_ID": "turbo"})
        form_guard({**valid, "num_frames": 243, "seconds": "10"})

    def test_streaming_scope_only_and_no_global_nan_replacement(self):
        self.assertIn("with _sing_nan_scope() as _counter", runtime.DECODE_INSERT)
        self.assertNotIn("torch.nan_to_num =", runtime.DECODE_INSERT)
        self.assertEqual(runtime.NAN_SHA, "425b31ed105dc490a2d9817a3769fa6a1c9f337bb21c63656cfc6c39eb0c4252")
        self.assertNotIn("get(\"H3_VARIANT_ID\") ==", runtime.FORM_INSERT)


class WireAndShellTests(unittest.TestCase):
    def test_multipart_reference_list_and_native50_dual_shifts(self):
        with tempfile.TemporaryDirectory() as tmp:
            image = Path(tmp).resolve() / "reference.png"
            data = b"\x89PNG\r\n\x1a\nsynthetic image"
            image.write_bytes(data)
            with patch.object(smoke, "DATA_ROOT", image.parent):
                fields, body, kind, ref = smoke.submission("A subject with natural sound.", image)
            self.assertEqual(fields["model"], runtime.ALIAS)
            self.assertEqual(fields["num_inference_steps"], 50)
            self.assertEqual(json.loads(fields["extra_params"]), {"task": "ref2va", "audio_flow_shift": 3})
            self.assertEqual(body.count(b'name="input_references"; filename='), 1)
            self.assertNotIn(b'name="input_reference";', body)
            self.assertNotIn(b"https://", body)
            self.assertTrue(kind.startswith("multipart/form-data; boundary="))
            self.assertIn(data, body)
            self.assertEqual(ref, {"path": str(image), "sha256": hashlib.sha256(data).hexdigest(),
                                   "bytes": len(data), "wire_field": "input_references", "role": smoke.REF_ROLE})

    def test_guarded_launcher_exact_private_instance_and_no_offload(self):
        source = (ROOT / "runtime/serve_singularity_variant.sh").read_text()
        for wanted in (str(runtime.TARGET), str(runtime.MODEL), str(runtime.RUN), "port=28476",
            'tp=2', 'usp=4', 'port=28478; tp=8; usp=1', '--tensor-parallel-size "$tp" --ulysses-degree "$usp"',
            '--text-encoder-tp-size 8', '--task-type ref2va',
            "--served-model-name minimax-h3-singularity-v2-ref2va", "VLLM_OMNI_910A_FLASH_ATTN=1"):
            self.assertIn(wanted, source)
        for bad in ("--enable-cpu-offload", "--enable-layerwise-offload", "--lora-path", "--use-hsdp", "--host 0.0.0.0"):
            self.assertNotIn(bad, source)
        self.assertIn("unset H3_VARIANT_ID", source)
        self.assertIn('${PYTHONPATH:+:$PYTHONPATH}', source)
        self.assertIn('unset VLLM_OMNI_ENABLE_CPU_OFFLOAD', source)
        self.assertIn("No CPU/layerwise/HSDP/LoRA/quant flags", source)

    def test_smoke_post_is_confined_to_the_async_videos_endpoint(self):
        # Requests and recovery are exercised via the stubbed transport in
        # tests.video_variants.test_singularity_smoke_contract. Keep this
        # static check limited to the endpoint/isolation invariants.
        source = (ROOT / "runtime/smoke_singularity_variant.py").read_text()
        posts = [node for node in ast.walk(ast.parse(source))
                 if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "json_request"
                 and any(kw.arg == "data" for kw in node.keywords)]
        self.assertEqual(len(posts), 1)
        self.assertEqual(ast.unparse(posts[0].args[1]), "base + '/videos'")
        self.assertIn('--after-reflection-failure', source)
        self.assertIn('singularity-submission-attempted.json', source)
        self.assertNotIn("/videos/sync", source)
        self.assertIn('visual_reference_fidelity_verified', source)


if __name__ == "__main__":
    unittest.main()
