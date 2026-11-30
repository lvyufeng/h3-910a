#!/usr/bin/env python3
"""Server-only one-native-QKV bypass canary; does not load a full model or sample.

Uses exact pinned Larry A/B and a resident vLLM QKVParallelLinear. Only one
projection is loaded; output is compared with the recommended two-F.linear
activation oracle, never a merged weight oracle. TP1 is a projection canary,
not a deploy topology. No image/audio/model download and no sampler fallback.
"""
from __future__ import annotations
import argparse
import hashlib
import inspect
import json
import os
from pathlib import Path
import socket
import sys

from community_contract import LARRY
from prepare_community import container, whole_file_pin
from larry_bypass import TPContext, TorchOps, _attach, _torch_factors, projection_plan

EXPECTED_LINEAR_SHA256 = "094fdf956c35bcfcb44b924a4ff60bb1768285963e4e1ae27f3022dd7e1e852d"


def cpu_sha(tensor):
    import torch
    x = tensor.detach().cpu().contiguous().view(torch.uint8).numpy()
    return hashlib.sha256(memoryview(x)).hexdigest()


def compare(a, b):
    import torch
    x, y = a.detach().cpu().contiguous(), b.detach().cpu().contiguous()
    equal = torch.equal(x.view(torch.uint8), y.view(torch.uint8))
    return {"raw_bits_equal": equal, "elements": x.numel(),
            "finite_cpu": bool(torch.isfinite(x.float()).all() and torch.isfinite(y.float()).all()),
            "word_mismatches": int(x.view(torch.int16).ne(y.view(torch.int16)).sum()),
            "max_abs_error": float((x.float() - y.float()).abs().max()),
            "a_sha256": cpu_sha(x), "b_sha256": cpu_sha(y)}


def run(args):
    if os.uname().sysname != "Linux" or socket.gethostname() != args.expect_host:
        raise ValueError("Canary requires the exact explicitly authorized Linux NPU host")
    if not args.acknowledge_fp16_candidate:
        raise ValueError("Explicit acknowledgement of FP16 vs upstream BF16 numerical candidate required")
    import torch
    import torch_npu  # noqa: F401
    from safetensors import safe_open
    import vllm.model_executor.layers.linear as native_linear
    if os.environ.get('ASCEND_RT_VISIBLE_DEVICES') != '0' or args.device != 0 or torch.npu.device_count()!=1:
        raise ValueError('exactly physical device 0 must be exposed for this canary')
    torch.npu.set_device(0)
    if torch.npu.get_device_name(0) != 'Ascend910A':
        raise ValueError('this candidate is limited to a true Ascend 910A')
    torch.npu.matmul.allow_hf32=False
    torch.set_num_threads(2)
    current_source = Path(inspect.getsourcefile(native_linear.QKVParallelLinear)).read_bytes()
    got_sha = hashlib.sha256(current_source).hexdigest()
    if got_sha != EXPECTED_LINEAR_SHA256:
        raise ValueError(f"Native linear source differs from reviewed canary pin: {got_sha}; re-review instead of fallback")
    # The CLI owns a private singleton HCCL group below; disable_tp=True
    # prevents projection sharding here, not in the deployed model.
    whole_file_pin(args.artifact, size=LARRY.size, digest=LARRY.sha256)
    from community_contract import adapter_pairs, validate_header
    validate_header(container(args.artifact)[0], LARRY)
    tp = TPContext((0,), 0, "single-projection TP1 canary; no service claim")
    plan = projection_plan("blocks.0.attn.qkv_proj", tp)
    device = torch.device("npu", args.device)
    with torch.inference_mode():
        module = native_linear.QKVParallelLinear(hidden_size=5376, head_size=128,
            total_num_heads=56, total_num_kv_heads=56, bias=False,
            params_dtype=torch.float16, quant_config=None, prefix="larry116.blocks.0.attn.qkv_proj",
            return_bias=True, disable_tp=True).to(device)
        rng = torch.Generator(device="cpu").manual_seed(args.seed)
        # No actual base file is invented/guessed. Synthetic FP16 W exercises
        # the real native module; --base-shard may replace it with checked base.
        source = {"kind": "synthetic deterministic FP16 base projection", "seed": args.seed}
        if args.base_shard is not None:
            if not args.base_sha256:
                raise ValueError("Actual base-shard canary requires an independently known whole-file SHA")
            whole_file_pin(args.base_shard, size=args.base_shard.stat().st_size, digest=args.base_sha256)
            key = "blocks.0.attn.qkv_proj.weight"
            with safe_open(str(args.base_shard), framework="pt", device="cpu") as checkpoint:
                weight = checkpoint.get_tensor(key)
            if tuple(weight.shape) != (21504, 5376) or weight.dtype not in (torch.bfloat16, torch.float16):
                raise ValueError("Unexpected actual native base QKV shape/dtype")
            if not bool(torch.isfinite(weight.float()).all()) or float(weight.float().abs().max()) > 65504:
                raise ValueError("Base projection contains nonfinite or FP16 overflow")
            source_dtype = str(weight.dtype)
            # Native source checkpoint is grouped; actual runtime parameter is contiguous.
            grouped = weight.reshape(56, 3, 128, 5376)
            weight = grouped.permute(1, 0, 2, 3).reshape(21504, 5376).to(torch.float16)
            module.weight.copy_(weight.to(device))
            source = {"kind": "actual native grouped checkpoint projection", "sha256": args.base_sha256,
                      "source_key": key, "source_dtype": source_dtype}
            del weight, grouped
        else:
            # Fill row chunks, rather than holding a second whole base on CPU/NPU.
            for row in range(0, 21504, 256):
                count = min(256, 21504 - row)
                value = (torch.randn((count, 5376), generator=rng, dtype=torch.float32) / 256).half()
                module.weight[row:row + count].copy_(value.to(device))
        x = (torch.randn((args.rows, 5376), generator=rng, dtype=torch.float32) / 8).half().to(device)
        pair = adapter_pairs()[plan.module + ".weight"]
        a, b = _torch_factors(args.artifact, pair, module, torch.float16)
        before_weight_sha = cpu_sha(module.weight)
        baseline, bias = module(x)
        if bias is not None:
            raise ValueError("Unexpected deferred base bias")
        # Exact recommended non-merged oracle with two explicit half outputs.
        oracle = baseline + torch.nn.functional.linear(torch.nn.functional.linear(x, a), b)
        binding = _attach(module, a, b, plan, tp, TorchOps())
        try:
            out, returned_bias = module(x)
            repeated, _ = module(x)
            torch.npu.synchronize()
            identity = compare(out, oracle)
            repeat = compare(repeated, out)
        finally:
            restored_receipt = binding.restore()
        restored, _ = module(x)
        torch.npu.synchronize()
        restore_identity = compare(restored, baseline)
        after_weight_sha = cpu_sha(module.weight)
        result = {"kind": "one native QKV activation-bypass canary", "alias": LARRY.alias,
                  "artifact_sha256": LARRY.sha256, "native_linear_sha256": got_sha,
                  "base_projection": source, "module": plan.module,
                  "input_shape": list(x.shape), "a_shape": list(a.shape), "b_shape": list(b.shape),
                  "precision": "fp16-candidate", "runtime_weight_offload": False,
                  "base_weight_sha_before": before_weight_sha, "base_weight_sha_after": after_weight_sha,
                  "vs_recommended_activation_oracle": identity, "repeat": repeat,
                  "restore_vs_baseline": restore_identity, "restore": restored_receipt,
                  "bias_returned": returned_bias is not None,
                  "no_sampler_used": True, "full_model_or_video_verified": False,
                  "tp1_projection_canary_not_deployment": True}
        result["passed"] = all(item["raw_bits_equal"] and item["finite_cpu"] for item in (identity, repeat, restore_identity)) and before_weight_sha == after_weight_sha
        if not result["passed"]:
            raise CanaryMismatch(result)
        return result


def native_single_rank(args):
    # ModelWeightParameter still queries the group with disable_tp=True.
    # This is a real singleton HCCL group, never a fake or a service layout.
    import torch
    import torch_npu  # noqa: F401
    from vllm.distributed.parallel_state import get_tp_group
    from vllm_omni.diffusion.distributed.parallel_state import (
        destroy_distributed_env, init_distributed_environment, initialize_model_parallel,
    )
    if (os.uname().sysname != 'Linux' or socket.gethostname()!=args.expect_host
            or not args.acknowledge_fp16_candidate or args.device!=0
            or os.environ.get('ASCEND_RT_VISIBLE_DEVICES')!='0' or torch.npu.device_count()!=1):
        raise ValueError('singleton canary requires the named host and exactly physical device 0')
    torch.npu.set_device(0)
    if torch.npu.get_device_name(0)!='Ascend910A':
        raise ValueError('not the authorized hardware')
    store=args.out.with_name(args.out.name+'.rendezvous')
    if store.exists() or store.is_symlink() or store.resolve()!=store:
        raise FileExistsError(store)
    try:
        init_distributed_environment(world_size=1,rank=0,local_rank=0,distributed_init_method=store.as_uri(),backend='hccl')
        initialize_model_parallel(tensor_parallel_size=1,backend='hccl')
        if torch.distributed.get_backend()!='hccl' or get_tp_group().world_size!=1:
            raise ValueError('wrong canary group')
        report=run(args)
        report['singleton_hccl_group']=True
        return report
    finally:
        if torch.distributed.is_initialized():
            destroy_distributed_env()
        if store.exists() and store.resolve()==store:
            store.unlink()


class CanaryMismatch(RuntimeError):
    def __init__(self, result):
        self.result = result
        super().__init__("Canary output/restore or weight identity failed")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--artifact", required=True, type=Path)
    p.add_argument("--expect-host", required=True)
    p.add_argument("--device", type=int, required=True)
    p.add_argument("--rows", type=int, default=16, choices=range(1, 129))
    p.add_argument("--seed", type=int, default=116)
    p.add_argument("--base-shard", type=Path)
    p.add_argument("--base-sha256")
    p.add_argument("--acknowledge-fp16-candidate", action="store_true")
    p.add_argument("--out", required=True, type=Path)
    args = p.parse_args()
    if args.out.exists() or args.out.is_symlink():
        p.error("Use a new evidence filename; prior failed attempts must remain")
    result, rc = {}, 0
    try:
        result = native_single_rank(args)
    except CanaryMismatch as exc:
        result = exc.result
        result["failure"] = str(exc)
        rc = 1
    except BaseException as exc:
        result = {"passed": False, "failure": {"type": type(exc).__name__, "message": str(exc)}}
        rc = 1
    with args.out.open("x") as handle:
        json.dump(result, handle, indent=2)
        handle.write("\n")
    print(json.dumps(result, indent=2))
    return rc


if __name__ == "__main__":
    sys.exit(main())
