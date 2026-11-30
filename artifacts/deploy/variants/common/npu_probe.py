#!/usr/bin/env python3
"""Small synthetic FP16/FP32 and HCCL correctness test; no model or media.

Invoke only on an empty, authorized host, in a private prepared environment.
This records device execution, not model load, quality, or inference latency.
"""
import json
import os
from datetime import timedelta
from time import perf_counter


def main():
    import torch
    import torch.distributed as dist
    import torch_npu  # noqa: F401 - explicit PrivateUse1 backend registration

    local = int(os.environ.get("LOCAL_RANK", "0"))
    world = int(os.environ.get("WORLD_SIZE", "1"))
    if world not in (1, 4, 8) or not 0 <= local < world or torch.npu.device_count() != world:
        raise RuntimeError("Probe requires an explicit 1, 4, or 8-device selection with matching workers")
    torch.npu.set_device(local)
    dev = torch.device("npu", local)
    # Never let the runtime introduce HF32 into FP32 comparison paths.
    if hasattr(torch.npu, "matmul"):
        torch.npu.matmul.allow_hf32 = False
    if hasattr(torch.npu, "conv"):
        torch.npu.conv.allow_hf32 = False
    generators = torch.arange(64 * 64, dtype=torch.float32, device="cpu").reshape(64, 64)
    a = ((generators % 7) - 3) / 16
    b = (((generators.T * 2) % 11) - 5) / 16
    expected = a @ b
    started = perf_counter()
    x = a.half().to(dev)
    y = b.half().to(dev)
    z = x @ y
    if z.device != dev or z.dtype != torch.float16:
        raise RuntimeError("matmul was not device FP16")
    torch.npu.synchronize()
    gemm_s = perf_counter() - started
    diff = (z.cpu().float() - expected).abs().max().item()
    if diff != 0:
        raise RuntimeError(f"FP16 matmul exact-grid mismatch: max_abs={diff}")
    # Powers of two plus small integer values keep precision and reduce checks unambiguous.
    stats = {"suite": "synthetic_no_model", "device": torch.npu.get_device_name(local),
             "rank": local, "world": world, "dtype": str(z.dtype), "matmul_first_s": round(gemm_s, 6),
             "matmul_max_abs": diff, "torch": str(torch.__version__),
             "torch_npu": str(torch_npu.__version__)}
    if world > 1:
        dist.init_process_group("hccl", timeout=timedelta(seconds=75))
        try:
            if str(dist.get_backend()) != "hccl" or dist.get_rank() != local or dist.get_world_size() != world:
                raise RuntimeError("HCCL rank or world mismatch")
            vec = torch.full((128,), local + 1, dtype=torch.float16, device=dev)
            start = perf_counter()
            dist.all_reduce(vec)
            torch.npu.synchronize()
            stats["hccl_all_reduce_s"] = round(perf_counter() - start, 6)
            value = world * (world + 1) // 2
            if not torch.all(vec.cpu() == value).item():
                raise RuntimeError("incorrect HCCL sum")
            stats["hccl_all_reduce_expected"] = value
            raw = torch.full((128,), local, dtype=torch.float16, device=dev)
            gathered = torch.empty(world * 128, dtype=torch.float16, device=dev)
            dist.all_gather_into_tensor(gathered, raw)
            torch.npu.synchronize()
            if gathered.cpu().view(world, 128).tolist() != [[float(i)] * 128 for i in range(world)]:
                raise RuntimeError("rank order or values wrong in HCCL gather")
            stats["hccl_fixed_all_gather_exact"] = True
        finally:
            dist.destroy_process_group()
    stats["peak_allocated_bytes"] = int(torch.npu.max_memory_allocated())
    print(json.dumps(stats, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
