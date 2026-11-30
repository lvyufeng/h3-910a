#!/usr/bin/env python3
"""Run bounded on-host tensor/weight smoke checks without a serving process.

This is deliberately not an end-to-end receipt. It uses real V1.2 LoRA slices
and tiny synthetic inputs, or Pika's actual six-step tensor wrapper with two
synthetic generator outputs. The full SHA check precedes any tensor load, and
neither model state nor media leaves the machine.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import socket
import sys
import time

UP = Path(__file__).resolve().parents[1]
TURBO_SHA = "4c94278f9207209c193efd489e89c992d225e3fb3986c3658cf992c1e51f7b39"
PIKA_SHA = "8ed6115d647ab11c1b38d04e63c4c6e1594128ae312f7b5635cd50563b7b9327"
SOURCES = {
    "turbo": (1543291302, TURBO_SHA),
    "pika": (2767274120, PIKA_SHA),
}


def file_sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def checked_source(profile, path):
    expected_size, expected_sha = SOURCES[profile]
    if (path.is_symlink() or not path.is_file() or path.name.endswith(".partial")
            or path.stat().st_size != expected_size or file_sha(path) != expected_sha):
        raise ValueError("real source file does not match the locked publisher artifact")
    return expected_sha


def turbo(torch, path, dev):
    from safetensors import safe_open

    sys.path.insert(0, str(UP / "lightx2v"))
    import upstream_contract as layout

    evidence = []
    # Full 56-head routing is checked on CPU first, including the noncontiguous
    # rows; small actual factors at the first target verify the device path.
    p = layout.grouped_row_permutation()
    if (len(p), len(set(p)), max(p)) != (21504, 21504, 21503) or p[128] != 384:
        raise RuntimeError("native grouped QKV permutation is not a bijection to packed QKV")
    with safe_open(str(path), framework="pt", device="cpu") as cs:
        for stem, ins, outs, expected_rank in (
                ("transformer_blocks.0.attn.to_q", 5376, 7168, 128),
                ("transformer_blocks.0.attn.to_k", 5376, 7168, 128),
                ("transformer_blocks.0.attn.to_v", 5376, 7168, 128),
                ("transformer_blocks.0.ff.net.0.proj", 5376, 28672, 128),
                ("transformer_blocks.0.adaln_proj.linear", 2688, 96768, 16),
                ("norm_out.linear", 2688, 10752, 16)):
            ak, bk = stem + ".lora_A.default.weight", stem + ".lora_B.default.weight"
            at, bt = cs.get_slice(ak), cs.get_slice(bk)
            if at.get_shape() != [expected_rank, ins] or bt.get_shape() != [outs, expected_rank]:
                raise RuntimeError(f"wrong adapter dimensions: {stem}")
            if float(cs.get_tensor(stem + ".alpha").item()) != expected_rank:
                raise RuntimeError(f"wrong alpha: {stem}")
            # Use an exactly representable seeded integer grid. We compare both
            # the released BF16->FP16 read and the two GEMM results explicitly.
            lhs = (((torch.arange(2 * 64, dtype=torch.float32) % 17) - 8) / 16).view(2, 64).half()
            aa = at[:, :64].to(torch.float16)
            # Diffusers [value | gate], native runtime gate first. These slices
            # come from different halves rather than relabelling one slice.
            bb = (torch.cat((bt[outs//2:outs//2+8, :], bt[:8, :]), dim=0)
                  if stem.endswith("ff.net.0.proj") else bt[:16, :]).to(torch.float16)
            exact_first = lhs.float() @ aa.T.float()
            expected = (exact_first.half().float() @ bb.T.float()).half()
            start = time.perf_counter()
            delta = (lhs.to(dev) @ aa.T.contiguous().to(dev)) @ bb.T.contiguous().to(dev)
            if dev.type == "npu":
                torch.npu.synchronize()
            took = time.perf_counter() - start
            if delta.device.type != dev.type or delta.dtype != torch.float16:
                raise RuntimeError(f"unexpected output device/dtype in {stem}")
            got = delta.cpu()
            if not torch.isfinite(got).all().item():
                raise RuntimeError(f"non-finite device output: {stem}")
            diff = (got.float() - expected.float()).abs()
            evidence.append({"target": stem, "rank": expected_rank, "shape": list(got.shape),
                             "max_abs_vs_fp16_cpu_oracle": float(diff.max().item()),
                             "nonzero_delta": bool(got.ne(0).any().item()),
                             "device_gemm_s_including_copies_and_first_build": round(took, 6)})
    return {"operation": "real_lightx2v_adapter_slices_two_fp16_gemms", "targets": evidence,
            "checkpoint_qkv_rows_grouped_not_contiguous": True, "full_dit_executed": False,
            "note": "Numerical differences are recorded, not treated as approval."}


def pika(torch, path, dev):
    from safetensors import safe_open

    sys.path.insert(0, str(UP / "pika"))
    from pika_tensor_runtime import TorchBackend, sample_fl2va

    seed = 436
    vid, aud = (1, 16, 16), (1, 12, 16)
    with safe_open(str(path), framework="pt", device="cpu") as cs:
        stem = "transformer_blocks.0.attn.to_q"
        if cs.metadata().get("base_revision") != "42ed227ee7df40d41602854ae760620d6eb651fe":
            raise RuntimeError("Pika adapter base revision mismatch")
        a, b = (cs.get_slice(stem + ".lora_A.default.weight"), cs.get_slice(stem + ".lora_B.default.weight"))
        if a.get_shape() != [128, 5376] or b.get_shape() != [7168, 128]:
            raise RuntimeError("Pika adapter dimensions mismatch")
        weights = ((b[:16, :].float() @ a[:, :16].float()).half()).to(dev)
        if weights.device.type != dev.type or not torch.isfinite(weights).all().item():
            raise RuntimeError("Pika adapter-derived projection did not reach configured device")
    call_count = 0

    def test_generator(*, noisy_image_or_video, conditional_dict, timestep, noisy_audio, audio_timestep):
        nonlocal call_count
        call_count += 1
        if (noisy_audio.device.type != dev.type or noisy_image_or_video.device.type != dev.type
                or noisy_audio.dtype != torch.float32 or noisy_image_or_video.dtype != torch.float32):
            raise RuntimeError("wrong trajectory storage or accelerator")
        # Synthetic two-modality generator; only one real adapter-derived
        # slice is used. This tests the tensor/RNG wrapper, not DiT semantics.
        return (noisy_image_or_video + float(timestep) * (noisy_image_or_video.half() @ weights).float(),
                noisy_audio + float(audio_timestep) * (noisy_audio.half() @ weights).float())

    start = time.perf_counter()
    result = sample_fl2va(backend=TorchBackend(torch, str(dev)), generator_fn=test_generator,
                          seed=seed, video_shape=vid, audio_shape=aud)
    if dev.type == "npu":
        torch.npu.synchronize()
    if (call_count, result.generator_calls, result.renoise_draws) != (6, 6, 10):
        raise RuntimeError("Pika sampler did not exercise the expected 6 calls and 10 draws")
    if not torch.isfinite(result.video).all().item() or not torch.isfinite(result.audio).all().item():
        raise RuntimeError("Pika wrapper emitted non-finite synthetic latents")
    return {"operation": "pika_renoise_tensor_wrapper_synthetic_generator", "generator_calls": call_count,
            "renoise_draws": result.renoise_draws, "video_shape": list(result.video.shape),
            "audio_shape": list(result.audio.shape), "dtype": str(result.video.dtype),
            "wrapper_wall_s_including_first_build": round(time.perf_counter()-start, 6),
            "full_dit_executed": False}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("profile", choices=SOURCES)
    p.add_argument("--expect-host", required=True)
    p.add_argument("--artifact", type=Path, required=True)
    p.add_argument("--device", choices=("cpu", "npu:0"), default="cpu")
    args = p.parse_args()
    if sys.platform != "linux" or socket.gethostname() != args.expect_host:
        p.error("not the named leased Linux test host")
    if args.device == "npu:0" and os.environ.get("ASCEND_RT_VISIBLE_DEVICES") != "0":
        p.error("this bounded smoke requires exactly visible device 0")
    digest = checked_source(args.profile, args.artifact)
    import torch

    torch.set_num_threads(2)
    if args.device == "npu:0":
        import torch_npu  # noqa: F401; register device, cannot silently fall back

        if torch.npu.device_count() != 1 or torch.npu.get_device_name(0) not in ("Ascend910A", "Ascend910B"):
            raise RuntimeError("not exactly one supported visible device")
        torch.npu.set_device(0)
        if hasattr(torch.npu, "matmul"):
            torch.npu.matmul.allow_hf32 = False
    dev = torch.device(args.device)
    with torch.inference_mode():
        result = (turbo if args.profile == "turbo" else pika)(torch, args.artifact, dev)
    print(json.dumps({"scope": "real_adapter_synthetic_tensor_smoke_not_e2e", "host": args.expect_host,
                      "device": args.device, "weight_sha256": digest, "torch": str(torch.__version__), **result},
                     sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
