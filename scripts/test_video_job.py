import contextlib
import io
import json
from pathlib import Path
import subprocess
import tempfile
from types import SimpleNamespace
import unittest
from urllib.error import HTTPError, URLError
from unittest.mock import patch

from scripts import video_job

ROOT = Path(__file__).resolve().parents[1]


class ClientTests(unittest.TestCase):
    def args(self, **kw):
        return SimpleNamespace(**({"tier": "h3", "task": None, "image": [], "size": None, "seconds": 5,
                                   "seed": 42, "prompt": "小猫玩耍", "aspect_ratio": None} | kw))

    def test_h3_text_requests_native_steps_and_explicit_ratio(self):
        fields, refs = video_job.submission(self.args(seconds=10, size="480x864"))
        self.assertEqual((fields["size"], fields["num_inference_steps"], fields["num_frames"], fields["aspect_ratio"]),
                         ("480x864", 49, 240, "9:16"))
        self.assertEqual(json.loads(fields["extra_params"]), {"task": "t2va"})
        self.assertNotIn("model", fields)
        self.assertEqual(refs, [])

    def test_h3_dual_frame_uses_only_ordered_input_references(self):
        first, last = Path("first.png"), Path("last.png")
        one, one_ref = video_job.submission(self.args(image=[first]))
        fields, refs = video_job.submission(self.args(image=[first, last]))
        self.assertEqual(json.loads(one["extra_params"]), {"task": "fl2va"})
        self.assertEqual(json.loads(fields["extra_params"]), {"task": "fl2va"})
        self.assertEqual(one_ref, [("input_reference", first)])
        self.assertEqual(refs, [("input_references", first), ("input_references", last)])

    def test_fasth3_requires_reference_and_uses_pdd_contract(self):
        with self.assertRaises(video_job.JobError):
            video_job.submission(self.args(tier="fasth3"))
        fields, refs = video_job.submission(self.args(tier="fasth3", image=[Path("cat.png")]))
        self.assertEqual((fields["num_inference_steps"], fields["guidance_scale"], fields["flow_shift"], fields["num_frames"]),
                         (8, 1, 12, 120))
        self.assertEqual(json.loads(fields["extra_params"]), {"task": "ref2va", "audio_flow_shift": 3})
        self.assertEqual(refs, [("input_references", Path("cat.png"))])
        self.assertNotIn("aspect_ratio", fields)

    def test_recovers_existing_job_after_transient_get_error(self):
        response = {"status": "completed", "inference_time_s": 123.4}
        with patch.object(video_job, "json_request", side_effect=[TimeoutError(), response]) as get, \
                contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(video_job.wait_for_job(None, "http://mock/v1/videos/id", 1, .01), response)
        self.assertEqual(get.call_count, 2)
        self.assertTrue(all("data" not in call.kwargs for call in get.call_args_list))

    def test_terminal_http_500_job_is_not_retried(self):
        err = HTTPError("http://mock", 500, "failed", {}, io.BytesIO(b'{"status":"failed"}'))
        with patch.object(video_job, "json_request", side_effect=err) as get:
            self.assertEqual(video_job.wait_for_job(None, "http://mock/v1/videos/id", 1, .01)["status"], "failed")
        self.assertEqual(get.call_count, 1)

    def test_lost_post_response_never_resubmits(self):
        with patch.object(video_job, "json_request", side_effect=URLError("lost")) as post, \
                contextlib.redirect_stderr(io.StringIO()) as output:
            self.assertEqual(video_job.main(["generate", "--tier", "h3", "--base", "http://mock/v1", "--prompt", "test"]), 1)
        self.assertEqual(post.call_count, 1)
        self.assertIn("POST was not repeated", output.getvalue())


class LauncherTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.model = self.root / "model"
        self.model.mkdir()
        self.cann = self.root / "cann"
        self.cann.mkdir()
        self.env = self.cann / "set_env.sh"
        self.env.write_text(":\n")
        self.cli = self.root / "vllm-omni"
        self.cli.write_text("#!/usr/bin/env bash\nprintf '%s\\n' \"$@\"\n")
        self.cli.chmod(0o700)
        (self.root / "python").symlink_to(Path(__import__("sys").executable))

    def launch(self, name, *args, **env):
        return subprocess.run(["bash", str(ROOT / "runtime" / name), *args], cwd=self.root, text=True, capture_output=True,
                              env={"PATH": "/usr/bin:/bin", "HOME": str(self.root), "MODEL": str(self.model),
                                   "PY": str(self.cli), "CANN_HOME": str(self.cann), "CANN_ENV": str(self.env),
                                   **env}, timeout=10)

    def test_h3_wrapper_does_not_inherit_distill_or_dit_offload(self):
        config = self.model / "FL2VA"
        (config / "transformer").mkdir(parents=True)
        (config / "model_index.json").write_text('{"_minimax_h3":{"tasks":["t2va","fl2va"]}}')
        output = self.launch("serve_h3_native.sh", "--existing-a-profile", LORA=str(self.cli), QUANT="x", HWR_ROOT="fake")
        self.assertEqual(output.returncode, 0, output.stderr)
        argv = output.stdout.splitlines()
        self.assertNotIn("--lora-path", argv)
        self.assertNotIn("--diffusion-quantization-config", argv)
        self.assertNotIn("--host-weight-runtime-root", argv)
        offload = json.loads(argv[argv.index("--diffusion-offload-config") + 1])
        self.assertEqual(offload["components"], ["text_encoder"])
        self.assertEqual(argv[argv.index("--host") + 1], "127.0.0.1")
        (config / "model_index.json").write_text('{"_minimax_h3":{"base_schedule":[1,0]}}')
        rejected = self.launch("serve_h3_native.sh", "--existing-a-profile")
        self.assertNotEqual(rejected.returncode, 0)
        self.assertIn("distilled", rejected.stderr)

    def test_fasth3_runs_single_stage_and_rejects_wrong_checkpoint(self):
        for directory in ("transformer", "text_encoder", "tokenizer", "processor", "video_vae", "audio_vae"):
            (self.model / directory).mkdir()
        meta = self.model / "fastvideo_inference.json"
        meta.write_text('{}')
        rejected = self.launch("serve_fasth3.sh", FASTH3_ROOT=str(self.root), H3_FA215_PKG=str(self.root))
        self.assertNotEqual(rejected.returncode, 0)
        meta.write_text(json.dumps({"schema": "fasth3-inference-contract-v1", "num_inference_steps": 8,
                                    "pdd_steps": 32, "model_type": "ref2va", "pdd_step_indices": list(range(0, 33, 4))}))
        output = self.launch("serve_fasth3.sh", FASTH3_ROOT=str(self.root), H3_FA215_PKG=str(self.root))
        self.assertEqual(output.returncode, 0, output.stderr)
        argv = output.stdout.splitlines()
        self.assertEqual(argv[argv.index("--task-type") + 1], "ref2va")
        self.assertEqual(argv[argv.index("--tensor-parallel-size") + 1], "8")
        self.assertNotIn("--deploy-config", argv)
        self.assertNotIn("--enable-distributed-layerwise-offload", argv)
        self.assertNotIn("--vae-patch-parallel-size", argv)
