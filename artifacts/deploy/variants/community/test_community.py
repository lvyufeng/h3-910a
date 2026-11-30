"""Portable tests: exact upstream header facts plus real reduced tensor IO/math.

No weights/media/network/NPU needed. Numerical tests use NumPy if available;
otherwise unittest reports skips explicitly. No production verification bypass
is exposed in the CLI: end-to-end fixtures patch pins only inside this test.
"""
from __future__ import annotations
import ast
from collections import Counter
from contextlib import ExitStack
import copy
import hashlib
import importlib.util
import json
from pathlib import Path
import struct
import sys
import tempfile
import unittest
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import community_contract as contract
import larry_sampler as sampler
import prepare_community as prep

try:
    import numpy as np
    import numpy.testing
except ImportError:
    np = None


def fixture(path, entries):
    header = {}
    raw = bytearray()
    for name, (dtype, shape, data) in entries.items():
        header[name] = {"dtype": dtype, "shape": list(shape), "data_offsets": [len(raw), len(raw) + len(data)]}
        raw.extend(data)
    encoded = json.dumps(header).encode()
    path.write_bytes(struct.pack("<Q", len(encoded)) + encoded + raw)
    return header, prep.container(path)[1]


def bf16(values):
    x = np.asarray(values, dtype="<f4")
    # Synthetic values in these tests are BF16-exact; truncate only fixture encoding.
    return (x.view("<u4") >> 16).astype("<u2").tobytes()


class Metadata(unittest.TestCase):
    def test_exact_pins(self):
        self.assertNotEqual(contract.SINGULARITY.alias, contract.LARRY.alias)
        for selected in (contract.SINGULARITY, contract.LARRY):
            header = contract.pinned_header(selected)
            self.assertEqual(contract.validate_header(header, selected), contract.specs(header))
            changed = copy.deepcopy(header)
            key = next(k for k in changed if k != "__metadata__")
            changed[key]["shape"][0] += 1
            with self.assertRaises(ValueError):
                contract.validate_header(changed, selected)

    def test_actual_singularity_unpruned_topology(self):
        specs = contract.native_specs()
        self.assertEqual(len(specs), 535)
        self.assertEqual(Counter(x[0] for x in specs.values()), {"F32": 13, "BF16": 522})
        layers = {int(k.split(".")[1]) for k in specs if k.startswith("blocks.")}
        self.assertEqual(layers, set(range(50)))
        self.assertEqual(specs["blocks.49.adaln_proj.linear.weight"], ("BF16", (96768, 2688)))
        self.assertEqual(specs["final_layer.adaln_proj.linear.weight"], ("BF16", (10752, 2688)))
        self.assertTrue(all("curve" not in k and "scale_weight" not in k for k in specs))

    def test_actual_larry_native_pairs_not_lightx2v(self):
        pairs = contract.adapter_pairs()
        self.assertEqual(len(pairs), 259)
        self.assertEqual(Counter(p["rank"] for p in pairs.values()), {16: 51, 64: 208})
        self.assertEqual(sum("adaln_proj" in k for k in pairs), 51)
        self.assertTrue(all(p["scale"] == 1 and p["alpha"] == p["rank"] for p in pairs.values()))
        self.assertEqual(pairs["blocks.0.attn.qkv_proj.weight"]["rank"], 64)
        self.assertNotIn("transformer_blocks.0.attn.to_q.weight", pairs)

    def test_no_invented_step_defaults(self):
        plan = contract.topology_plan(contract.LARRY.alias)
        self.assertEqual(plan["evaluations"], 6)
        self.assertEqual((plan["video_shift"], plan["audio_shift"]), (12, 3))
        self.assertFalse(plan["npu_validated"])
        self.assertTrue(plan["merge_not_activation_bypass_equivalence"])
        self.assertIsNone(contract.topology_plan(contract.SINGULARITY.alias)["evaluations"])
        with self.assertRaises(ValueError):
            contract.topology_plan(contract.SINGULARITY.alias, 8)
        with self.assertRaises(ValueError):
            contract.topology_plan(contract.LARRY.alias, 49)

    def test_pinned_small_code_hashes_and_config(self):
        for name in ("hf_code_receipts.json", "github_code_receipts.json", "base_code_receipts.json", "loader_code_receipts.json"):
            for row in json.loads((contract.SOURCES / name).read_text()):
                data = (contract.SOURCES / row["file"]).read_bytes()
                self.assertEqual(len(data), row["bytes"])
                self.assertEqual(hashlib.sha256(data).hexdigest(), row["sha256"])
                self.assertEqual(hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest(), row["git_blob_sha1"])
        for partition in ("FL2VA", "Ref2VA"):
            config = prep.pinned_json(partition + "_transformer_config.json")
            self.assertEqual({k: config[k] for k in contract.ARCH}, contract.ARCH)
            index = prep.pinned_json(partition + "_transformer_model.safetensors.index.json")
            self.assertEqual(set(index["weight_map"]), set(contract.native_specs()))
        self.assertEqual(len(json.loads((contract.SOURCES / "base_fl2va_shards.json").read_text())["shards"]), 13)

    def test_module_ast_is_portable_and_no_weight_download_code(self):
        for name in ("community_contract.py", "prepare_community.py", "larry_sampler.py"):
            ast.parse((HERE / name).read_text())
        text = (HERE / "prepare_community.py").read_text()
        self.assertNotIn("urlopen", text)
        self.assertNotIn("requests.get", text)


class Schedule(unittest.TestCase):
    @staticmethod
    def upstream_functions():
        # Execute only six selected arithmetic functions from the pinned source,
        # not its torch/CUDA/model-loading main. This is an independent oracle.
        tree = ast.parse((contract.SOURCES / "larry_generate.py").read_text())
        names = {"shift_sigma", "time_shift_sigma", "time_shift_slope", "timesteps", "audio_sigma", "audio_slope", "sample"}
        nodes = [copy.deepcopy(n) for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in names]
        for node in nodes:
            node.decorator_list = []
        env = {"SHIFT_VIDEO": 12., "SHIFT_AUDIO": 3.}
        exec(compile(ast.fix_missing_locations(ast.Module(body=nodes, type_ignores=[])), "<pinned sampler arithmetic>", "exec"), env)
        return env

    def test_step_grid_matches_exact_upstream(self):
        upstream = self.upstream_functions()
        for steps in (4, 6, 8):
            self.assertEqual(sampler.timesteps(steps), upstream["timesteps"](steps))
            grid = sampler.timesteps(steps)
            self.assertEqual((grid[0], grid[-1]), (1, 0))
            self.assertEqual(len(grid), steps + 1)

    def test_dual_clock_matches_upstream_scalar_path_and_count(self):
        upstream = self.upstream_functions()
        for steps in (4, 6, 8):
            calls = []
            def vfn(v, a, sigma):
                calls.append(sigma)
                return 1.25 + v * .1, sampler.time_shift_slope(sigma) * (.2 + a * .05)
            expected = upstream["sample"](vfn, 1., 2., sampler.timesteps(steps))
            calls.clear()
            result = sampler.sample(vfn, 1., 2., steps=steps, velocity_contract=sampler.CONTRACT)
            self.assertEqual(result, expected)
            self.assertEqual(len(calls), steps)

    def test_audio_clock_not_applied_twice(self):
        def vfn(v, a, sigma):
            return 2., 3. * sampler.time_shift_slope(sigma)
        out = sampler.sample(vfn, 2., 3., velocity_contract=sampler.CONTRACT)
        self.assertAlmostEqual(out[0], 0., places=13)
        self.assertAlmostEqual(out[1], 0., places=13)
        with self.assertRaises(ValueError):
            sampler.sample(vfn, 2., 3., velocity_contract="ModelSamplingAV")

    def test_explicit_geometry(self):
        five = sampler.geometry(832, 480, 124)
        self.assertEqual(five["video"], [1, 24, 37, 30, 52])
        self.assertEqual(sampler.geometry(1344, 768, 243)["video"], [1, 24, 72, 48, 84])
        for args in ((831, 480, 124), (832, 480, 125), (832, 480, 49)):
            with self.assertRaises(ValueError):
                sampler.geometry(*args)


class ContainerGuards(unittest.TestCase):
    def test_invalid_json_and_offsets_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "bad.safetensors"
            for raw in (b'{"x":{},"x":{}}', b'{"x":{"dtype":"BF16","shape":[1],"data_offsets":[1,3]}}'):
                path.write_bytes(struct.pack("<Q", len(raw)) + raw + b"\0\0\0")
                with self.assertRaises(ValueError):
                    prep.container(path)

    def test_qkv_inverse_is_not_identity(self):
        perm = prep.row_permutation(12, heads=2, head_dim=2)
        self.assertEqual(perm, (0, 1, 4, 5, 8, 9, 2, 3, 6, 7, 10, 11))
        self.assertEqual(set(perm), set(range(12)))
        with self.assertRaises(ValueError):
            prep.row_permutation(9, heads=2, head_dim=2)

    def test_apply_rejects_client_before_loading_tensor_payload(self):
        with patch.object(prep.os, "uname", return_value=type("U", (), {"sysname": "Darwin"})()):
            with self.assertRaisesRegex(ValueError, "Linux"):
                prep.prepare(alias=contract.LARRY.alias, artifact=None, base_model=None, out=None,
                             expect_host="designated-server", apply=True)


@unittest.skipIf(np is None, "NumPy absent: run numerical tests in bundled dependency Python or on staging server")
class RealTensorIO(unittest.TestCase):
    def test_singularity_prefix_qkv_conversion_and_f32_bits(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "input.safetensors"
            rows = np.arange(24, dtype=np.float32).reshape(12, 2)
            f32 = struct.pack("<II", 0x80000000, 0x3f800001)
            _, entries = fixture(path, {"qkv": ("BF16", rows.shape, bf16(rows)),
                                        "island": ("F32", (2,), f32)})
            converted = b"".join(prep.transformed_chunks("blocks.0.attn.qkv_proj.weight", entries["qkv"],
                source_contiguous_qkv=True, rows_per_chunk=3, heads=2, head_dim=2))
            got = np.frombuffer(converted, dtype="<f2").reshape(12, 2)
            expected = np.concatenate([rows.reshape(3, 2, 2, 2)[stream, head]
                                       for head in range(2) for stream in range(3)])
            np.testing.assert_array_equal(got, expected)
            self.assertNotEqual(converted, rows.astype("<f2").tobytes())
            self.assertEqual(b"".join(prep.transformed_chunks("island", entries["island"], source_contiguous_qkv=False)), f32)

    def test_larry_merge_qkv_scatter_and_fc1_no_swap(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            base = np.arange(24, dtype=np.float32).reshape(12, 2) / 8
            a = np.array([[.5, -.25], [.25, .5]], dtype=np.float32)
            b = np.arange(24, dtype=np.float32).reshape(12, 2) / 16
            _, base_entries = fixture(root / "base.safetensors", {"qkv": ("BF16", base.shape, bf16(base))})
            _, adapter = fixture(root / "lora.safetensors", {"a": ("BF16", a.shape, bf16(a)), "b": ("BF16", b.shape, bf16(b))})
            pair = {"a": "a", "b": "b", "rank": 2}
            result = b"".join(prep.transformed_chunks("blocks.0.attn.qkv_proj.weight", base_entries["qkv"],
                source_contiguous_qkv=False, pair=pair, adapter=adapter, rows_per_chunk=5, heads=2, head_dim=2))
            expected = (base + b[list(prep.row_permutation(12, heads=2, head_dim=2))] @ a).astype("<f2")
            np.testing.assert_array_equal(np.frombuffer(result, dtype="<f2").reshape(12, 2), expected)
            fc1 = b"".join(prep.transformed_chunks("blocks.0.mlp.fc1.weight", base_entries["qkv"],
                source_contiguous_qkv=False, pair=pair, adapter=adapter, rows_per_chunk=5))
            np.testing.assert_array_equal(np.frombuffer(fc1, dtype="<f2").reshape(12, 2), (base + b @ a).astype("<f2"))

    def test_overflow_nonfinite_rejected_without_clipping(self):
        for data in (np.array([float("inf")]), np.array([float("nan")]), np.array([65536.])):
            with self.assertRaises(ValueError):
                prep.encode_f16(data)

    def test_writer_alignment_payload_and_digest(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _, entries = fixture(root / "in.safetensors", {"a": ("BF16", (2, 2), bf16([[1, 2], [3, 4]]))})
            dest = root / "out.safetensors"
            row = prep.write_shard(dest, entries, lambda name, entry: prep.transformed_chunks(name, entry, source_contiguous_qkv=False))
            header, tensors = prep.container(dest)
            self.assertEqual(tensors["a"].dtype, "F16")
            self.assertEqual(tensors["a"].data_start % 8, 0)
            self.assertEqual(row["sha256"], prep.sha256(dest))
            np.testing.assert_array_equal(np.frombuffer(prep.slice_bytes(tensors["a"]), dtype="<f2"), [1, 2, 3, 4])
            with self.assertRaises(FileExistsError):
                prep.write_shard(dest, entries, lambda name, entry: ())

    def test_complete_prepare_publication_and_refuse_replay(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            base = root / "base"
            part = base / "Ref2VA"
            (part / "transformer").mkdir(parents=True)
            (part / "video_vae").mkdir()
            # An upstream receipt must never become our output receipt symlink.
            (base / "prepare_receipt.json").write_text('{"source":true}')
            (part / "prepare_receipt.json").write_text('{"source_partition":true}')
            (part / "model_index.json").write_text('{}')
            (part / "transformer/config.json").write_text('{}')
            artifact = root / "source.safetensors"
            key = "condition_proj.weight"
            header, _ = fixture(artifact, {contract.PREFIX + key: ("BF16", (2, 2), bf16([[1, 2], [3, 4]]))})
            index = {"metadata": {"total_size": 8}, "weight_map": {key: "model-00001-of-00001.safetensors"}}
            output = root / "new"
            pins = lambda name: copy.deepcopy(index) if name.endswith("index.json") and "transformer_" in name else {}
            with ExitStack() as stack:
                stack.enter_context(patch.object(prep.os, "uname", return_value=type("U", (), {"sysname": "Linux"})()))
                stack.enter_context(patch.object(prep.socket, "gethostname", return_value="test-host"))
                stack.enter_context(patch.object(prep, "whole_file_pin", side_effect=lambda path, **kwargs: None))
                stack.enter_context(patch.object(prep, "validate_header", side_effect=lambda actual, selected: self.assertEqual(actual, header)))
                stack.enter_context(patch.object(prep, "pinned_json", side_effect=pins))
                result = prep.prepare(alias=contract.SINGULARITY.alias, artifact=artifact, base_model=base,
                                      out=output, expect_host="test-host", apply=True)
                self.assertTrue(result["applied"])
                self.assertFalse(result["npu_validated"])
                self.assertTrue((output / "Ref2VA/video_vae").is_symlink())
                self.assertTrue((output / "prepare_receipt.json").is_file())
                self.assertFalse((output / "prepare_receipt.json").is_symlink())
                self.assertEqual((base / "prepare_receipt.json").read_text(), '{"source":true}')
                self.assertEqual((part / "prepare_receipt.json").read_text(), '{"source_partition":true}')
                shard = output / "Ref2VA/transformer/model-00001-of-00001.safetensors"
                self.assertEqual(prep.container(shard)[1][key].dtype, "F16")
                with self.assertRaises(FileExistsError):
                    prep.prepare(alias=contract.SINGULARITY.alias, artifact=artifact, base_model=base,
                                 out=output, expect_host="test-host", apply=True)
    def test_larry_complete_prepare_includes_adaln_and_failure_receipt(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            base = root / "base"
            part = base / "FL2VA"
            (part / "transformer").mkdir(parents=True)
            (part / "model_index.json").write_text('{}')
            (part / "transformer/config.json").write_text('{}')
            name = "blocks.0.adaln_proj.linear.weight"
            a = np.array([[.5, -.25]], dtype=np.float32)
            b = np.array([[.25], [.5]], dtype=np.float32)
            _, base_entries = fixture(part / "transformer/model-00001-of-00001.safetensors",
                                      {name: ("BF16", (2, 2), bf16([[1, 2], [3, 4]]))})
            artifact = root / "adapter.safetensors"
            header, _ = fixture(artifact, {"a": ("BF16", a.shape, bf16(a)), "b": ("BF16", b.shape, bf16(b))})
            index = {"metadata": {"total_size": 8}, "weight_map": {name: "model-00001-of-00001.safetensors"}}
            output = root / "new"
            with ExitStack() as stack:
                stack.enter_context(patch.object(prep.os, "uname", return_value=type("U", (), {"sysname": "Linux"})()))
                stack.enter_context(patch.object(prep.socket, "gethostname", return_value="test-host"))
                stack.enter_context(patch.object(prep, "whole_file_pin", side_effect=lambda path, **kwargs: None))
                stack.enter_context(patch.object(prep, "validate_header", side_effect=lambda actual, selected: self.assertEqual(actual, header)))
                stack.enter_context(patch.object(prep, "pinned_json", return_value={}))
                stack.enter_context(patch.object(prep, "load_official_base", return_value=(base_entries, index)))
                stack.enter_context(patch.object(prep, "adapter_pairs", return_value={name: {"a": "a", "b": "b", "rank": 1}}))
                result = prep.prepare(alias=contract.LARRY.alias, artifact=artifact, base_model=base,
                                      out=output, expect_host="test-host", apply=True)
                self.assertTrue(result["applied"])
                self.assertTrue(result["base_full_shards_verified"])
                entry = prep.container(output / "FL2VA/transformer/model-00001-of-00001.safetensors")[1][name]
                expected = (np.array([[1, 2], [3, 4]]) + b @ a).astype("<f2")
                np.testing.assert_array_equal(np.frombuffer(prep.slice_bytes(entry), dtype="<f2").reshape(2, 2), expected)
                failed = root / "failed"
                with patch.object(prep, "write_shard", side_effect=ValueError("synthetic conversion failure")):
                    with self.assertRaisesRegex(ValueError, "synthetic conversion"):
                        prep.prepare(alias=contract.LARRY.alias, artifact=artifact, base_model=base,
                                     out=failed, expect_host="test-host", apply=True)
                self.assertFalse(failed.exists())
                self.assertTrue((root / "failed.prepare.claim").is_file())
                receipt = json.loads((root / "failed.partial/prepare_failure.json").read_text())
                self.assertFalse(receipt["completed"])
                self.assertEqual(receipt["failure"]["type"], "ValueError")


if __name__ == "__main__":
    unittest.main()
