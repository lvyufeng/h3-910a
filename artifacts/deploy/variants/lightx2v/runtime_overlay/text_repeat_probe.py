#!/usr/bin/env python3
r"""R324 isolated native FP16 text-only TP8 repeat diagnostic (stdout hashes only).

Run only on a separately leased owned host, with the private runtime and verified
on-host FL2VA checkpoint. No service, LoRA, DiT, vision pixels, cached conditioning,
activation archive or model download is used. This script never writes a receipt
or tensor file. Diagnostic hooks perform bounded D2H hashing and alter scheduling;
NEITHER traced nor untraced call times here certify encoder<2s or model quality.

Example operator ABI (only after a live lease; exact staged paths required):
  VLLM_OMNI_910A_TE_DTYPE=fp16 VLLM_OMNI_910A_TEXT_HF_MATH=1 \
  VLLM_OMNI_910A_NO_FUSED_ACT=1 VLLM_OMNI_910A_NO_FUSED_NORM=1 \
  ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
  torchrun --nproc_per_node=8 --master_port=<private-port> text_repeat_probe.py \
    --execute-on-owned-lease --expected-host=<leased-hostname> \
    --runtime=/absolute/h3-variants-... --checkpoint=/absolute/MiniMax-H3/FL2VA

These text flags match the private Turbo launcher. TEXT_HF_MATH enables Hugging
Face compatibility routines subject to their own device/dtype checks; it is not
Ascend HF32. Ascend matmul/conv HF32 stays disabled. The callable bindings are
observed in this probe, not inferred to match the R323 served process or stream.

Optional --expected-ids-sha256/--expected-tags-sha256 pin the original request.
Without them, the actual native renderer hashes are reported, but identity to the
R323 request is explicitly UNKNOWN; a 49-token shape is not an identity proof.
The default prompt is the exact R323 prompt supplied by the task owner.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib
import inspect
import json
import os
from pathlib import Path
import re
import socket
import sys
import time
from types import SimpleNamespace

# Keep imports of this offline-testable module free of torch/vLLM/NPU side effects.
sys.dont_write_bytecode = True
ENCODER_MODULE = "vllm_omni.diffusion.models.minimax_h3.encoder"
PREPROCESS_MODULE = "vllm_omni.model_executor.models.minimax_h3.preprocessing"
SOURCE_PINS = {
    "omni/vllm_omni/diffusion/models/minimax_h3/encoder.py": "689d58abd69c12306639dff730a30f40772194b22dbfa40470875f1a69313012",
    "omni/vllm_omni/model_executor/models/minimax_h3/preprocessing.py": "65e9af43b96ae4b3f28c669fc76d845a88fe6184759296d08e689857003a1d13",
}
PROMPT = ("A steady close-up of a bright blue ceramic mug on a sunlit wooden table. "
          "A hand places a small silver spoon next to the mug, making a gentle metallic clink. "
          "Quiet room ambience, natural light, no text or music.")
EXPECTED_TOKENS, HIDDEN_WIDTH, TEXT_LAYERS, WORLD_SIZE = 49, 5120, 50, 8
MAX_LEAF_BYTES, MAX_PASS_BYTES, MAX_EVENTS = 64 * 2**20, 2 * 2**30, 4096
TEXT_LAUNCH_ENV = {
    "VLLM_OMNI_910A_TE_DTYPE": "fp16",
    "VLLM_OMNI_910A_TEXT_HF_MATH": "1",
    "VLLM_OMNI_910A_NO_FUSED_ACT": "1",
    "VLLM_OMNI_910A_NO_FUSED_NORM": "1",
    "ASCEND_RT_VISIBLE_DEVICES": "0,1,2,3,4,5,6,7",
}
FORBIDDEN_TEXT_ENV = ("VLLM_OMNI_910A_TEXT_FP32_LINEAR", "VLLM_OMNI_910A_TEXT_PAD_KV")
OFF_TEXT_VALUES = ("", "0", "false", "off", "no")
TRACED_FUNCTIONS = ("_apply_rotary_pos_emb", "_scaled_dot_product_attention")


def sha_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(8 * 2**20), b""):
            h.update(block)
    return h.hexdigest()


def raw_fingerprint(data, *, shape, dtype, element_size):
    """Pure CPU buffer ABI; return only metadata/hash, never raw values."""
    shape = list(shape)
    if any(type(n) is not int or n < 0 for n in shape) or type(element_size) is not int or element_size <= 0:
        raise ValueError("invalid dense tensor geometry")
    elements = 1
    for n in shape:
        elements *= n
    view = memoryview(data).cast("B")
    if view.nbytes != elements * element_size or view.nbytes > MAX_LEAF_BYTES:
        raise ValueError("tensor bytes do not match shape or exceed bounded hash budget")
    return {"shape": shape, "dtype": str(dtype), "nbytes": view.nbytes,
            "sha256": hashlib.sha256(view).hexdigest()}


def tensor_fingerprint(tensor, torch):
    nbytes = tensor.numel() * tensor.element_size()
    if nbytes > MAX_LEAF_BYTES:
        raise ValueError("unexpected activation size; no unbounded D2H hash")
    # The temporary CPU bytes die on return. No tensor/array is printed, saved,
    # broadcast, inserted as model input or retained as a CPU inference oracle.
    cpu = tensor.detach().to("cpu").contiguous()
    bits = cpu.reshape(-1).view(torch.uint8).numpy()
    return raw_fingerprint(bits, shape=cpu.shape, dtype=cpu.dtype, element_size=cpu.element_size())


def final_output_proofs(hidden, torch):
    """Keep the exact installed BF16 return visible; mirror only delivery cast.

    The pinned 689d58 encoder stores/computes text in FP16 but `_encode` still
    returns BF16. Native encode_ids must not be patched to hide that ABI. The
    pipeline subsequently delivers FP16; both boundaries are hashed separately.
    """
    if tuple(hidden.shape) != (49, 5120) or hidden.dtype != torch.bfloat16 or hidden.device.type != "cpu":
        raise ValueError("pinned native encode_ids must return its actual CPU BF16 [49,5120] ABI")
    if not bool(torch.isfinite(hidden).all()):
        raise FloatingPointError("actual native text state is not finite")
    delivered = hidden.to(torch.float16)
    if not bool(torch.isfinite(delivered).all()):
        raise FloatingPointError("pipeline-equivalent FP16 return overflows")
    return {"native_encode_ids": tensor_fingerprint(hidden, torch),
            "pipeline_equivalent_cpu_fp16_cast": tensor_fingerprint(delivered, torch),
            "cast_scope": "CPU mirror of pipeline dtype delivery, not actual GPU broadcast evidence"}


def flatten_leaves(value, is_tensor, path="$"):
    if is_tensor(value):
        return [(path, value)]
    if value is None:
        return []
    if isinstance(value, (list, tuple)):
        return [leaf for i, item in enumerate(value) for leaf in flatten_leaves(item, is_tensor, f"{path}[{i}]")]
    if isinstance(value, dict):
        if any(not isinstance(key, str) for key in value):
            raise TypeError("non-string tensor-container key")
        return [leaf for key in sorted(value) for leaf in flatten_leaves(value[key], is_tensor, f"{path}.{key}")]
    # Positional metadata/scalars are not activations and must not be logged.
    if isinstance(value, (bool, int, float, str)):
        return []
    raise TypeError("unexpected hook container: " + type(value).__name__)


def compare_traces(reference, current):
    """Find first changed *executed* boundary; missing/extra stages fail closed."""
    limit = min(len(reference), len(current))
    for i in range(limit):
        a, b = reference[i], current[i]
        if a["stage"] != b["stage"] or a["call"] != b["call"]:
            return {"equal": False, "kind": "execution_order_changed", "index": i,
                    "reference_stage": a["stage"], "current_stage": b["stage"]}
        if a["leaves"] != b["leaves"]:
            match = re.search(r"text\.layer\.(\d+)", a["stage"])
            return {"equal": False, "kind": "tensor_metadata_or_bits_changed", "index": i,
                    "stage": a["stage"], "layer": int(match.group(1)) if match else None,
                    "reference_leaves": a["leaves"], "current_leaves": b["leaves"]}
    if len(reference) != len(current):
        return {"equal": False, "kind": "execution_count_changed", "index": limit,
                "reference_events": len(reference), "current_events": len(current)}
    return {"equal": True, "first_difference": None}


def trace_digest(events):
    return hashlib.sha256(json.dumps(events, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def verify_sources(runtime):
    root = Path(runtime)
    if not root.is_absolute() or root.resolve(strict=True) != root or not root.is_dir():
        raise ValueError("runtime must be an exact existing absolute private directory")
    if not root.name.startswith("h3-variants-") or root.stat().st_uid != os.getuid() or root.stat().st_mode & 0o077:
        raise ValueError("owner-private h3-variants-* runtime required; production tree is refused")
    result = {}
    for rel, expected in SOURCE_PINS.items():
        path = root / rel
        if path.resolve(strict=True) != path or not path.is_file() or sha_file(path) != expected:
            raise ValueError("exact installed source pin mismatch: " + rel)
        result[rel] = expected
    return result


def validate_args(args, environ, hostname):
    if not args.execute_on_owned_lease:
        raise ValueError("explicit owned-lease execution acknowledgement is required; this does not acquire a lease")
    if hostname != args.expected_host:
        raise ValueError("not the operator-named leased host")
    if any(environ.get(name) != str(expected) for name, expected in (("WORLD_SIZE", 8), ("LOCAL_WORLD_SIZE", 8))):
        raise ValueError("require eight real torchrun ranks on one host")
    if not 0 <= int(environ.get("RANK", "-1")) < 8 or environ.get("RANK") != environ.get("LOCAL_RANK"):
        raise ValueError("unexpected global/local rank mapping")
    if args.repeats not in (2, 3) or args.min_host_free_gib < 80:
        raise ValueError("require two/three repeats and at least the 80GiB host safety floor")
    for value in (args.expected_ids_sha256, args.expected_tags_sha256, args.expected_weight_index_sha256):
        if value is not None and not re.fullmatch(r"[0-9a-f]{64}", value):
            raise ValueError("expected hashes must be full lower-case SHA256 digests")
    if args.expected_tokens != EXPECTED_TOKENS or args.prompt != PROMPT:
        raise ValueError("this probe is pinned to the owner-supplied R323 prompt/49-token workload")


def validate_text_environment(environ):
    """Check the private Turbo text lane before importing Torch or creating TP."""
    for name, expected in TEXT_LAUNCH_ENV.items():
        if environ.get(name) != expected:
            raise ValueError(f"private Turbo text diagnostic requires {name}={expected}")
    for name in FORBIDDEN_TEXT_ENV:
        if environ.get(name, "").lower() not in OFF_TEXT_VALUES:
            raise ValueError("refuse unrelated experimental encoder mode: " + name)
    names = (*TEXT_LAUNCH_ENV, *FORBIDDEN_TEXT_ENV,
             "VLLM_OMNI_910A_SDPA_SHIM", "VLLM_OMNI_910A_ATTN_CHUNK")
    return {name: environ.get(name) for name in names}


def effective_text_bindings(encoder_module, torch):
    """Inspect the functions actually bound after the platform is initialized."""
    names = (*TRACED_FUNCTIONS, "_text_hf_math_enabled")
    bindings = {name: getattr(encoder_module, name, None) for name in names}
    # The encoder's short-sequence function may call this shim, or the NPU
    # platform may have replaced the encoder function itself. Observe both.
    bindings["torch.nn.functional.scaled_dot_product_attention"] = torch.nn.functional.scaled_dot_product_attention
    for name, function in bindings.items():
        if not callable(function):
            raise RuntimeError("missing effective native text function: " + name)
    if bindings["_text_hf_math_enabled"]() is not True:
        raise RuntimeError("pinned encoder does not observe TEXT_HF_MATH=1")
    return bindings


def binding_fingerprints(bindings):
    result = {}
    for name, function in bindings.items():
        try:
            source_sha = hashlib.sha256(inspect.getsource(function).encode()).hexdigest()
        except (OSError, TypeError):
            source_sha = None  # e.g. a built-in, not evidence of a source match
        result[name] = {"module": getattr(function, "__module__", None),
                        "qualname": getattr(function, "__qualname__", None),
                        "python_source_sha256_if_available": source_sha}
    return result


def verify_bindings_restored(before, after):
    if before.keys() != after.keys() or any(after[name] is not function for name, function in before.items()):
        raise RuntimeError("effective text function binding changed during the repeat diagnostic")


def host_available_bytes():
    for line in Path("/proc/meminfo").read_text().splitlines():
        if line.startswith("MemAvailable:"):
            return int(line.split()[1]) * 1024
    raise RuntimeError("cannot establish host memory safety budget")


def weight_plan(encoder, index):
    params = dict(encoder.named_parameters())
    needed = []
    for name in sorted(index):
        mapped = encoder._map_weight_name(name)
        if mapped is not None and mapped[0] in params:
            if not name.startswith("model.language_model."):
                raise ValueError("text-only owner unexpectedly requests non-text weights")
            needed.append(name)
    if not needed or any(name.startswith("model.visual.") for name in needed):
        raise ValueError("empty or non-text checkpoint selection")
    return needed


def module_targets(encoder):
    model = encoder.text_model
    if len(model.layers) != TEXT_LAYERS:
        raise ValueError("must execute all original 50 text layers")
    result = [("embedding", model.embed_tokens), ("text.rotary", model.rotary_emb), ("text.root", model)]
    for i, layer in enumerate(model.layers):
        stem = f"text.layer.{i:02d}"
        result.append((stem, layer))
        for path in ("input_layernorm", "self_attn", "self_attn.qkv_proj", "self_attn.q_norm", "self_attn.k_norm",
                     "self_attn.o_proj", "post_attention_layernorm", "mlp", "mlp.gate_up_proj", "mlp.down_proj"):
            module = layer
            for part in path.split("."):
                module = getattr(module, part)
            result.append((stem + "." + path, module))
    return result


class HashTrace:
    def __init__(self, targets, torch):
        self.targets, self.torch = targets, torch
        self.events, self.calls, self.hashed_bytes, self.handles = [], {}, 0, []

    def _record(self, name, value):
        number = self.calls.get(name, 0)
        self.calls[name] = number + 1
        leaves = []
        for path, tensor in flatten_leaves(value, self.torch.is_tensor):
            self.hashed_bytes += tensor.numel() * tensor.element_size()
            if self.hashed_bytes > MAX_PASS_BYTES or len(self.events) >= MAX_EVENTS:
                raise ValueError("bounded diagnostic pass budget exceeded")
            leaves.append({"path": path, **tensor_fingerprint(tensor, self.torch)})
        self.events.append({"stage": name, "call": number, "leaves": leaves})

    def __enter__(self):
        try:
            for name, module in self.targets:
                def pre(owner, inputs, kwargs, name=name):
                    self._record(name + ".input", {"args": inputs, "kwargs": kwargs})
                    return None
                def post(owner, inputs, kwargs, output, name=name):
                    self._record(name + ".output", output)
                    return None
                self.handles.append(module.register_forward_pre_hook(pre, with_kwargs=True))
                self.handles.append(module.register_forward_hook(post, with_kwargs=True))
        except BaseException:
            self.__exit__(None, None, None)
            raise
        return self

    def __exit__(self, *unused):
        for handle in self.handles:
            handle.remove()
        self.handles.clear()
        return False

    def receipt(self, reference=None):
        required = ["embedding", "text.root", *[f"text.layer.{i:02d}" for i in range(TEXT_LAYERS)]]
        required.extend("native_function." + name for name in TRACED_FUNCTIONS)
        for name in required:
            expected = TEXT_LAYERS if name.startswith("native_function.") else 1
            if self.calls.get(name + ".output") != expected:
                raise RuntimeError("missing/repeated actual native text execution boundary: " + name)
        return {"events": len(self.events), "hashed_bytes": self.hashed_bytes,
                "sequence_sha256": trace_digest(self.events),
                "first_difference_vs_first_traced": compare_traces(reference, self.events) if reference is not None else None,
                "module_calls": {name: self.calls.get(name + ".output", 0) for name, _ in self.targets},
                "native_function_calls": {name: self.calls.get("native_function." + name + ".output", 0)
                                          for name in TRACED_FUNCTIONS},
                "layer_output_hashes": {entry["stage"]: entry["leaves"] for entry in self.events
                                        if re.fullmatch(r"text\.layer\.\d+\.output", entry["stage"])}}


class FunctionTrace:
    """Observe native functional call sites which bypass qkv module hooks."""
    def __init__(self, module, trace):
        self.module, self.trace, self.saved = module, trace, {}

    def __enter__(self):
        try:
            for name in TRACED_FUNCTIONS:
                original = getattr(self.module, name)
                if not callable(original):
                    raise RuntimeError("effective native text function is not callable: " + name)
                self.saved[name] = original
                def observed(*args, _name=name, _original=original, **kwargs):
                    self.trace._record("native_function." + _name + ".input", {"args": args, "kwargs": kwargs})
                    output = _original(*args, **kwargs)
                    self.trace._record("native_function." + _name + ".output", output)
                    return output
                setattr(self.module, name, observed)
        except BaseException:
            self.__exit__(None, None, None)
            raise
        return self

    def __exit__(self, *unused):
        for name, original in self.saved.items():
            setattr(self.module, name, original)
        self.saved.clear()
        return False


def emit(payload):
    print("H3_TEXT_REPEAT_PROBE " + json.dumps(payload, sort_keys=True, allow_nan=False), flush=True)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--runtime", required=True, type=Path)
    p.add_argument("--checkpoint", required=True, type=Path, help="verified existing FL2VA directory, never a download destination")
    p.add_argument("--expected-host", required=True)
    p.add_argument("--execute-on-owned-lease", action="store_true")
    p.add_argument("--prompt", default=PROMPT)
    p.add_argument("--expected-tokens", type=int, default=EXPECTED_TOKENS)
    p.add_argument("--expected-ids-sha256")
    p.add_argument("--expected-tags-sha256")
    p.add_argument("--expected-weight-index-sha256")
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--min-host-free-gib", type=int, default=80)
    args = p.parse_args(argv)
    r = {"scope": "isolated_native_text_only_hash_diagnostic_not_latency_or_quality_acceptance", "completed": False,
         "no_raw_tensor_files_or_transfers": True, "production_modified": False,
         "installed_source_contract_gap": "689d58 encoder has FP16 text parameters but native BF16 encode_ids return; both native and delivery-cast hashes remain visible, never silently changed",
         "served_process_equivalence_verified": False,
         "issue": "https://github.com/lvyufeng/h3-910a/issues/22", "passes": []}
    try:
        validate_args(args, os.environ, socket.gethostname())
        r["text_environment"] = validate_text_environment(os.environ)
        r["source_pins"] = verify_sources(args.runtime)
        if not args.checkpoint.is_absolute() or not args.checkpoint.is_dir():
            raise ValueError("explicit existing absolute FL2VA checkpoint required")
        os.environ["HF_HUB_OFFLINE"] = os.environ["TRANSFORMERS_OFFLINE"] = "1"
        sys.path.insert(0, str(args.runtime / "omni"))
        import torch
        import torch_npu  # noqa: F401
        from torch import nn
        from safetensors import safe_open
        from transformers import Qwen2TokenizerFast, Qwen3VLConfig
        from vllm_omni.platforms import current_omni_platform
        from vllm_omni.diffusion.distributed.parallel_state import (
            init_distributed_environment, initialize_model_parallel, init_world_group, destroy_distributed_env)
        rank, local = int(os.environ["RANK"]), int(os.environ["LOCAL_RANK"])
        r["rank"] = rank
        device = torch.device("npu", local)
        torch.npu.set_device(local)
        if torch.npu.get_device_name(local) != "Ascend910A":
            raise RuntimeError("the private Turbo text repeat probe requires a true Ascend910A")
        current_omni_platform.set_device(device)
        torch.npu.matmul.allow_hf32 = torch.npu.conv.allow_hf32 = False
        torch.set_num_threads(2)
        try:
            init_distributed_environment(world_size=8, rank=rank, local_rank=local, distributed_init_method="env://", backend="hccl")
            initialize_model_parallel(tensor_parallel_size=8, sequence_parallel_size=1, ulysses_degree=1, ring_degree=1, backend="hccl")
            group = init_world_group(ranks=list(range(8)), local_rank=local, backend="hccl")
            if group.world_size != 8 or group.rank_in_group != rank or torch.distributed.get_world_size(group.device_group) != 8:
                raise RuntimeError("encoder must have eight real HCCL TP ranks")
            module, prep = importlib.import_module(ENCODER_MODULE), importlib.import_module(PREPROCESS_MODULE)
            for obj, rel in ((module, next(iter(SOURCE_PINS))), (prep, list(SOURCE_PINS)[1])):
                if Path(obj.__file__).resolve() != args.runtime / rel:
                    raise RuntimeError("import selected a different installed runtime")
            effective_bindings = effective_text_bindings(module, torch)
            r["effective_function_bindings"] = binding_fingerprints(effective_bindings)
            r["hf_compatibility_flag_seen_by_encoder"] = True

            def memory_gate():
                available = host_available_bytes()
                if available < args.min_host_free_gib * 2**30:
                    raise MemoryError("host MemAvailable below the operator safety floor")
                return available
            r["host_available_before_bytes"] = memory_gate()
            checkpoint = args.checkpoint / "text_encoder"
            index_path = checkpoint / "model.safetensors.index.json"
            index_sha = sha_file(index_path)
            if args.expected_weight_index_sha256 is not None and index_sha != args.expected_weight_index_sha256:
                raise ValueError("checkpoint weight-index pin mismatch")
            config = Qwen3VLConfig.from_pretrained(str(checkpoint), trust_remote_code=False, local_files_only=True)
            class NoVision(nn.Module):
                def __init__(self):
                    super().__init__()
                    self.config = SimpleNamespace(spatial_merge_size=int(config.vision_config.spatial_merge_size))
                    self.calls = 0
                def forward(self, *a, **kw):
                    self.calls += 1
                    raise RuntimeError("text-only diagnostic must never execute vision")
            # Same native class/method/loader; only uncalled vision weights are
            # omitted. The real embedding and all fifty text layers are loaded.
            encoder = module.MiniMaxH3Qwen3VLEncoder(str(checkpoint), device=device, load_model=False, encoder_group=group, quant_config=None)
            encoder.image_token_id, encoder.video_token_id = int(config.image_token_id), int(config.video_token_id)
            encoder._tp_size = 8
            encoder.vision = NoVision()
            encoder.text_model = module.MiniMaxH3Qwen3VLTextModel(group, config.text_config, 50, torch.float16, quant_config=None)
            index = json.loads(index_path.read_text())["weight_map"]
            needed = weight_plan(encoder, index)
            names = set(dict(encoder.named_parameters()))
            def weights():
                for filename in sorted({index[name] for name in needed}):
                    memory_gate()
                    path = checkpoint / filename
                    if not path.is_file() or path.resolve().parent != checkpoint.resolve():
                        raise ValueError("checkpoint index escaped the verified component directory")
                    with safe_open(str(path), framework="pt", device="cpu") as f:
                        for name in needed:
                            if index[name] == filename:
                                yield name, f.get_tensor(name)
            loaded = encoder.load_weights(weights())
            if loaded != names:
                raise RuntimeError("original native loader did not fill every real text parameter")
            encoder.eval().to(device)
            if any(param.dtype != torch.float16 or param.device != device for param in encoder.parameters()):
                raise RuntimeError("unexpected text weight dtype/device")
            layer0 = encoder.text_model.layers[0]
            shard = {"embedding": list(encoder.text_model.embed_tokens.weight.shape),
                     "qkv": list(layer0.self_attn.qkv_proj.weight.shape),
                     "gate_up": list(layer0.mlp.gate_up_proj.weight.shape),
                     "o_proj": list(layer0.self_attn.o_proj.weight.shape), "down": list(layer0.mlp.down_proj.weight.shape)}
            qkv = layer0.self_attn.qkv_proj
            if qkv._tp_size != 8 or qkv._tp_rank != rank or qkv.local_num_heads != config.text_config.num_attention_heads // 8:
                raise RuntimeError("actual QKV partition disagrees with the real encoder TP8 group")
            r["weights"] = {"weight_index_sha256": index_sha, "expected_weight_index_verified": args.expected_weight_index_sha256 is not None,
                            "full_shard_content_hashes_verified_by_this_probe": False,
                            "native_loaded_parameter_count": len(loaded), "real_text_layers": len(encoder.text_model.layers),
                            "tp_size": group.world_size, "tp_rank": group.rank_in_group, "rank0_layer_shard_geometry_on_this_rank": shard,
                            "parameter_bytes": sum(param.numel() * param.element_size() for param in encoder.parameters())}
            tokenizer = Qwen2TokenizerFast.from_pretrained(str(args.checkpoint), subfolder="tokenizer", local_files_only=True)
            ids, tags = prep.build_minimax_h3_presentation(tokenizer, prompt=args.prompt, task="t2va", condition_labels=[],
                    image_grid_thw=None, video_grid_thw=None, video_timestamps=None, merge_size=encoder.vision.config.spatial_merge_size)
            if tuple(ids.shape) != (49,) or tags.shape != ids.shape or ids.dtype != torch.long or tags.dtype != torch.long:
                raise ValueError("native original renderer did not produce the expected 49-token/tags contract")
            if not torch.equal(tags, torch.ones_like(tags)) or bool(((ids == encoder.image_token_id) | (ids == encoder.video_token_id)).any()):
                raise ValueError("text-only task cannot contain visual placeholders or non-text tags")
            input_proof = {"ids": tensor_fingerprint(ids, torch), "tags": tensor_fingerprint(tags, torch)}
            for label, expected in (("ids", args.expected_ids_sha256), ("tags", args.expected_tags_sha256)):
                if expected is not None and input_proof[label]["sha256"] != expected:
                    raise ValueError("original request input hash mismatch: " + label)
            r["input"] = {**input_proof, "render_task": "t2va", "prompt_utf8_sha256": hashlib.sha256(args.prompt.encode()).hexdigest(),
                          "r323_input_identity_verified": args.expected_ids_sha256 is not None and args.expected_tags_sha256 is not None,
                          "r323_comparison_if_not_pinned": "unknown_not_inferred_from_49_token_shape"}
            targets = module_targets(encoder)
            traced_reference = clean_reference = None
            for traced in (False, True):
                for repeat in range(args.repeats):
                    memory_gate()
                    before_input = {"ids": tensor_fingerprint(ids, torch), "tags": tensor_fingerprint(tags, torch)}
                    if before_input != input_proof:
                        raise RuntimeError("original renderer inputs mutated between forwards")
                    torch.distributed.barrier()
                    torch.npu.synchronize()
                    start = time.perf_counter()
                    trace = HashTrace(targets, torch) if traced else None
                    with torch.inference_mode():
                        if trace is None:
                            hidden = encoder.encode_ids(ids)
                        else:
                            with trace, FunctionTrace(module, trace):
                                hidden = encoder.encode_ids(ids)
                    torch.npu.synchronize()
                    elapsed = time.perf_counter() - start
                    final = final_output_proofs(hidden, torch)
                    if not traced and clean_reference is None:
                        clean_reference = final
                    row = {"phase": "hooked_diagnostic" if traced else "unhooked_diagnostic", "repeat": repeat,
                           "elapsed_s_not_speed_acceptance": elapsed, "final_hidden": final,
                           "final_equal_to_first_unhooked": final == clean_reference}
                    if trace is not None:
                        row["trace"] = trace.receipt(traced_reference)
                        if traced_reference is None:
                            traced_reference = trace.events
                    if {"ids": tensor_fingerprint(ids, torch), "tags": tensor_fingerprint(tags, torch)} != input_proof:
                        raise RuntimeError("renderer ids/tags changed during encode_ids")
                    if encoder.vision.calls or torch.npu.matmul.allow_hf32 or torch.npu.conv.allow_hf32:
                        raise RuntimeError("vision or forbidden reduced-precision mode entered the text-only probe")
                    r["passes"].append(row)
                    emit({"rank": rank, **row})
                    del hidden, trace
            if validate_text_environment(os.environ) != r["text_environment"]:
                raise RuntimeError("private Turbo text environment changed during the diagnostic")
            verify_bindings_restored(effective_bindings, effective_text_bindings(module, torch))
            r["effective_function_bindings_restored"] = True
            r["source_pins_after_execution"] = verify_sources(args.runtime)
            r["diagnostic_only_no_numeric_tolerance_or_promotion"] = True
            r["completed"] = True
        finally:
            if torch.distributed.is_initialized():
                destroy_distributed_env()
    except BaseException as exc:
        r["failure"] = {"type": type(exc).__name__, "message": str(exc)}
        raise
    finally:
        emit(r)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
