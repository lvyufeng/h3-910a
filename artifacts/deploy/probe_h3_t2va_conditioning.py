#!/usr/bin/env python3
"""A-host T2VA conditioning probe: original resident FP16 encoder, no denoising.

Run with torchrun only after claiming all eight NPUs. This is not a server or a
new model recipe. It uses the R124 encoder in a private module, the deployed
raw-text tokenizer/presentation and the real FP16 conditioning broadcast.
Only summary JSON leaves each rank. No model weights or activations are saved.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import itertools
import json
import os
from pathlib import Path
import socket
import time

ENCODER_SHA = "0959895b778fc0900d785250b71279055d3940d975f3523909856072960f5026"
INDEX_SHA = "06c952c569285870b811989b794b9766493e280fb77fbcb957fc4e5fcf25403a"
TOKENIZER_SHA = "a5d85b6dcc535e6b93115a9ef287e6132fdbf30270da6218194ba742261173c7"
PIPELINE_SHA = "d6bdeefd6ca0424d2cc8e3c441e3736538d6a989d21b595c109d79650f9bd399"


def verify(path, expected):
    actual = hashlib.sha256(path.read_bytes()).hexdigest()
    if actual != expected:
        raise RuntimeError(f"Unexpected source or index SHA-256 at {path}: {actual}")


def compare(torch, a, b):
    if a.shape != b.shape or a.dtype != b.dtype or a.device.type != "cpu" or b.device.type != "cpu":
        raise ValueError("Comparisons require equal-shape and equal-dtype CPU snapshots")
    x, y = a.double(), b.double()
    finite = bool(torch.isfinite(x).all() and torch.isfinite(y).all())
    if not finite:
        return {"finite": False, "nonfinite_a": int((~torch.isfinite(x)).sum()),
                "nonfinite_b": int((~torch.isfinite(y)).sum())}
    delta = y - x
    return {"finite": True, "changed_words": int((a.view(torch.int16) != b.view(torch.int16)).sum()),
            "numel": a.numel(), "max_abs_delta": float(delta.abs().max()),
            "relative_l2": float(delta.norm() / x.norm()) if x.norm() != 0 else None}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--encoder", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--dit-prefix", action="store_true", help="Also check the original DiT front-end and block 0 (no full forward)")
    args = parser.parse_args()
    if socket.gethostname() != "mseco" or os.environ.get("WORLD_SIZE") != "8":
        raise RuntimeError("This probe is scoped to all eight NPUs on ts-217 (mseco)")
    for key, expected in {"VLLM_OMNI_910A_TE_DTYPE": "fp16", "VLLM_OMNI_910A_TEXT_HF_MATH": "1",
                          "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"}.items():
        if os.environ.get(key) != expected:
            raise RuntimeError(f"Require {key}={expected} before torch import")
    rank, local = int(os.environ["RANK"]), int(os.environ["LOCAL_RANK"])
    if not args.out.is_dir() or args.out.is_symlink() or args.out.stat().st_mode & 0o077:
        raise RuntimeError("Outputs must be in an existing private experiment directory")
    checkpoint = args.checkpoint.resolve(strict=True)
    text_encoder = checkpoint / "text_encoder"
    index = text_encoder / "model.safetensors.index.json"
    verify(index, INDEX_SHA)
    verify(checkpoint / "tokenizer/tokenizer.json", TOKENIZER_SHA)
    verify(args.encoder, ENCODER_SHA)
    out = args.out / f"rank{rank}.json"
    if out.exists():
        raise FileExistsError(out)

    import torch
    import torch_npu  # noqa: F401
    from safetensors import safe_open
    from transformers import Qwen2TokenizerFast
    from vllm.distributed.parallel_state import get_tp_group, get_tensor_model_parallel_world_size
    from vllm_omni.diffusion.distributed.parallel_state import (
        destroy_distributed_env, get_sequence_parallel_world_size, get_sp_group,
        init_distributed_environment, init_world_group, initialize_model_parallel,
    )
    from vllm_omni.diffusion.models.minimax_h3 import pipeline_minimax_h3 as pipeline
    from vllm_omni.model_executor.models.minimax_h3.preprocessing import build_minimax_h3_presentation

    verify(Path(pipeline.__file__), PIPELINE_SHA)
    spec = importlib.util.spec_from_file_location("_h3_encoder_r124_private", args.encoder)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    device = torch.device(f"npu:{local}")
    torch.npu.set_device(local)
    torch.npu.matmul.allow_hf32 = False
    torch.npu.conv.allow_hf32 = False
    torch.set_num_threads(4)
    report = {"rank": rank, "pid": os.getpid(), "completed": False,
              "scope": "standalone resident R124 TP8 FP16 text encoder and deployed pipeline broadcast; no DiT, VAE, offload or BF16 model inference",
              "cases": [], "encoder_sha256": ENCODER_SHA, "pipeline_sha256": PIPELINE_SHA,
              "weights_index_sha256": INDEX_SHA, "tokenizer_sha256": TOKENIZER_SHA}
    encoder_group = None

    def publish(path):
        with path.open("x") as stream:
            json.dump(report, stream, ensure_ascii=False, indent=2, allow_nan=False)

    try:
        init_distributed_environment(world_size=8, rank=rank, local_rank=local,
                                     distributed_init_method="env://", backend="hccl")
        initialize_model_parallel(tensor_parallel_size=2, sequence_parallel_size=4,
                                  ulysses_degree=4, ring_degree=1, backend="hccl")
        encoder_group = init_world_group(ranks=list(range(8)), local_rank=local, backend="hccl")
        assert get_tensor_model_parallel_world_size() == 2 and get_sequence_parallel_world_size() == 4
        assert encoder_group.world_size == 8
        report.update(diag_DiT_tp_group=list(get_tp_group().ranks),
                      diag_usp_group=list(get_sp_group().ranks), encoder_group=list(encoder_group.ranks))
        started = time.perf_counter()
        encoder = module.MiniMaxH3Qwen3VLEncoder(str(text_encoder), device=device, load_model=True,
                                                encoder_group=encoder_group, quant_config=None)
        mapping = json.loads(index.read_text())["weight_map"]
        files = {}
        for name, filename in mapping.items():
            if encoder._map_weight_name(name) is not None:
                files.setdefault(filename, []).append(name)

        def weights():
            for filename, names in sorted(files.items()):
                with safe_open(str(text_encoder / filename), framework="pt", device="cpu") as handle:
                    for name in sorted(names):
                        yield name, handle.get_tensor(name)

        report["loaded_weight_names"] = len(encoder.load_weights(weights()))
        encoder.eval().to(device)
        assert len(encoder.text_model.layers) == 50 and encoder.tp_size == 8
        assert all(p.dtype == torch.float16 and p.device == device for p in encoder.parameters()
                   if p.is_floating_point())
        report["resident_parameter_bytes"] = sum(p.numel() * p.element_size() for p in encoder.parameters())
        report["setup_s"] = time.perf_counter() - started
        tok = Qwen2TokenizerFast.from_pretrained(str(checkpoint), subfolder="tokenizer", local_files_only=True)
        ids = {}
        for label, subject in {"A": "小猫", "B": "小兔"}.items():
            ids[label], tags = build_minimax_h3_presentation(
                tok, prompt=f"做一个{subject}的视频", task="t2va", condition_labels=[],
                image_grid_thw=None, video_grid_thw=None, video_timestamps=None, merge_size=2)
            assert ids[label].numel() == 5 and bool((tags == 1).all())
        assert int((ids["A"] != ids["B"]).sum()) == 1
        values = []
        for label in ("A", "B", "A", "B", "A"):
            torch.distributed.barrier()
            torch.npu.synchronize()
            started = time.perf_counter()
            raw = encoder.encode_ids(ids[label]).contiguous()
            assert raw.shape == (5, 5120) and raw.dtype == torch.float16 and raw.device.type == "cpu"
            received = pipeline._broadcast_tensor(raw if rank == 0 else None, dtype=torch.float16, device=device)
            received = received.cpu().contiguous()
            torch.npu.synchronize()
            check = {"case": label, "elapsed_s_with_sync_and_broadcast": time.perf_counter() - started,
                     "hidden_finite": bool(torch.isfinite(raw).all()),
                     "hidden_max_abs": float(raw.float().abs().max()),
                     "hidden_sha256": hashlib.sha256(raw.view(torch.uint8).numpy().tobytes()).hexdigest(),
                     "broadcast_sha256": hashlib.sha256(received.view(torch.uint8).numpy().tobytes()).hexdigest(),
                     "raw_vs_rank0_broadcast": compare(torch, raw, received),
                     "offline_only_bf16_roundtrip": compare(torch, received, received.bfloat16().half())}
            report["cases"].append(check)
            values.append((label, raw, received))
        report["pairs"] = [{"indexes": [i, j], "different_subject": a[0] != b[0],
                            "raw": compare(torch, a[1], b[1]), "broadcast": compare(torch, a[2], b[2])}
                           for (i, a), (j, b) in itertools.combinations(enumerate(values), 2)]
        report["peak_allocated_bytes"] = torch.npu.max_memory_allocated(device)
        report["encoder_completed"] = True
        if args.dit_prefix:
            from h3_t2va_boundary_trace import open_trace
            from h3_t2va_dit_prefix_probe import run_prefix

            publish(out.with_suffix(".encoder.json"))
            # All outputs stay in this process; do not save activation tensors.
            del encoder
            torch.npu.empty_cache()
            fa_cache = args.out / "fa-cache"
            fa_cache.mkdir(mode=0o700, exist_ok=True)
            if fa_cache.resolve(strict=True) != args.out.resolve(strict=True) / "fa-cache":
                raise RuntimeError("FA build cache must be inside this private probe output directory")
            with open_trace(out.with_suffix(".dit.jsonl"), rank, torch.npu.synchronize) as trace:
                with trace.span("dit.prefix"):
                    report["dit_prefix"] = run_prefix(torch, pipeline, device, values[:3], trace, fa_cache=fa_cache)
        report["completed"] = True
    except Exception as exc:
        report["error"] = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        try:
            publish(out)
        finally:
            if encoder_group is not None:
                encoder_group.destroy()
            if torch.distributed.is_initialized():
                destroy_distributed_env()


if __name__ == "__main__":
    main()
