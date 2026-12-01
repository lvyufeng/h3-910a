#!/usr/bin/env python3
"""True-device canary: bind the real Pika FL2VA adapter through the real Omni manager.

Scope, deliberately narrow and labelled: **one** native grouped QKV projection of
one real 910A, TP1, with the actual published Pika artifact.  This is an adapter
binding and numerical canary, not a service, not a transformer, and not an
end-to-end claim.

What it proves, against real weights only (no mocks, no predictions):

1. the adapter file is the published one -- full SHA256 re-read in place;
2. the real 624-tensor F32 census converts to exactly 312 native module names,
   52 packed ``mlp.fc1`` modules, and **three independent q/k/v LoRA A matrices
   per block** (never merged, never replicated);
3. ``DiffusionLoRAManager`` binds those factors into a real
   ``QKVParallelLinear`` through the sub-suffix path that
   ``stacked_params_mapping`` produces;
4. the bound projection equals the FP16 oracle ``base + (x A^T) B^T``, and the
   F32 -> FP16 cost is **measured and declared**, not assumed;
5. disabling the adapter restores the base output bit-exactly.

Reuses the audited mapping in ``pika_peft_dynamic`` and the deployment shape of
``lightx2v/runtime_overlay/smoke_npu.py``.  It refuses to run anywhere but the
exact leased host and a true 910A.

Run (the lead uploads/launches; no remote access happens from here)::

    python3 pika_real_manager_canary.py \
        --expect-host ascend58 \
        --adapter /path/fl2va/adapter.safetensors \
        --base-shard /path/blocks.0.attn.qkv_proj.safetensors \
        --base-shard-sha256 <official shard sha256> \
        --out /path/new-receipt.json
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import os
import socket
import time
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import pika_peft_dynamic as P

#: The published Pika FL2VA artifact this canary is allowed to bind.
PIKA_ADAPTER_SHA256 = P.FL2VA_ADAPTER_SHA256
EXPECTED_MODULE_COUNT = 312
EXPECTED_FC1_COUNT = 52
EXPECTED_BLOCKS = 52
LORA_ID = 126
BASE_SHA = '0b3386565e476bfdea287e9ea9f269d036e5c649ed14bb9b4afac1dc4661bd2a'
FIRST_BLOCK = "transformer.blocks.0"
QKV_PREFIX = FIRST_BLOCK + ".attn.qkv_proj"
FC1_PREFIX = FIRST_BLOCK + ".mlp.fc1"

#: Pika's per-block adapter factor dtype is F32; the 910A stack computes FP16.
SOURCE_DTYPE = "float32"
COMPUTE_DTYPE = "float16"

CANARY_SCOPE = "actual_omni_dynamic_manager_first_grouped_qkv_only_not_e2e"


def require_new_receipt(path: Path) -> None:
    """The receipt must be a brand-new file whose directory exists.

    ``Path.resolve()`` is deliberately not compared to the input, and a symlinked
    parent (``/tmp`` -> ``/private/tmp`` on macOS) is allowed: those checks reject
    perfectly usable paths. Opening with ``"x"`` is what actually guarantees no
    existing receipt is overwritten.
    """
    if path.exists() or path.is_symlink():
        raise FileExistsError(f"receipt path already exists: {path}")
    parent = path.parent
    if not parent.is_dir():
        raise NotADirectoryError(f"receipt directory does not exist: {parent}")


def sha256_file(path: Path) -> str:
    """Full-file SHA256, streamed: the check is in-place, not from a manifest."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def require_exact_artifact(path: Path, expected_sha256: str) -> str:
    if not path.is_file():
        raise FileNotFoundError(f"adapter not found: {path}")
    actual = sha256_file(path)
    if actual != expected_sha256:
        raise ValueError(
            f"adapter SHA256 mismatch: got {actual}, expected {expected_sha256}. "
            "This canary will not bind a different artifact."
        )
    return actual


def load_real_header(path: Path) -> dict[str, Any]:
    """Header of the real artifact, read from the file itself."""
    return P.read_safetensors_header(path)


def audit_conversion(header: Mapping[str, Any]) -> dict[str, Any]:
    """Prove the census and the no-merged-A rule before touching a device."""
    report = P.validate_real_header(header)
    if not report["ok"]:
        raise ValueError(f"real header fails the pinned contract: {report['problems']}")
    spec = P.spec_from_real_header(header)
    receipt = P.conversion_receipt(header)
    tensors = P._header_tensors(header)

    native_modules: set[str] = set()
    qkv_a_by_block: dict[str, list[str]] = {}
    fc1_modules: set[str] = set()
    for key in tensors:
        prefix, leaf, side = P.split_adapter_key(key)
        native_module = P.PIKA_NATIVE_MODULE[leaf].format(prefix=P.map_prefix(prefix))
        native_modules.add(native_module)
        if leaf == "ff.net.0.proj" and side == "a":
            fc1_modules.add(native_module)
        if leaf in ("attn.to_q", "attn.to_k", "attn.to_v") and side == "a":
            qkv_a_by_block.setdefault(P.map_prefix(prefix), []).append(leaf)

    if len(native_modules) != EXPECTED_MODULE_COUNT:
        raise ValueError(f"expected {EXPECTED_MODULE_COUNT} native module names, got {len(native_modules)}")
    if len(fc1_modules) != EXPECTED_FC1_COUNT:
        raise ValueError(f"expected {EXPECTED_FC1_COUNT} fc1 modules, got {len(fc1_modules)}")
    if len(qkv_a_by_block) != EXPECTED_BLOCKS:
        raise ValueError(f"expected {EXPECTED_BLOCKS} blocks, got {len(qkv_a_by_block)}")
    for block, leaves in qkv_a_by_block.items():
        if sorted(leaves) != ["attn.to_k", "attn.to_q", "attn.to_v"]:
            raise ValueError(f"{block} does not carry three separate q/k/v A matrices: {sorted(leaves)}")
    if any(name.endswith(".attn.qkv_proj") for name in native_modules):
        raise ValueError("conversion produced a merged qkv_proj module; q/k/v must stay independent")
    return {
        "spec": spec,
        "receipt": receipt,
        "module_count": len(native_modules),
        "fc1_count": len(fc1_modules),
        "block_count": len(qkv_a_by_block),
        "rank": report["rank"],
        "alpha": report["alpha"],
        "swiglu_order": P.REAL_SWIGLU_ORDER,
    }


# ------------------------------------------------------------------ oracle math
def lora_delta(x: Any, a: Any, b: Any, *, torch_module: Any = None) -> Any:
    """``(x @ A^T) @ B^T`` -- the adapter's contribution, dtype-preserving."""
    if torch_module is not None and P._is_torch_tensor(x):
        return (x @ a.transpose(0, 1)) @ b.transpose(0, 1)
    try:
        import numpy as _np  # noqa: PLC0415
    except ImportError as error:  # pragma: no cover
        raise P.PikaBindingError("neither torch nor numpy available for the oracle") from error
    return (_np.asarray(x) @ _np.asarray(a).T) @ _np.asarray(b).T


def fp16_oracle(base: Any, x: Any, a: Any, b: Any, *, torch_module: Any = None) -> tuple[Any, Any]:
    """Return ``(fp16_oracle, f32_reference)``.

    ``fp16_oracle`` is what the deployed FP16 path should produce; the F32
    reference is the same algebra without the FP16 rounding, so their difference
    *is* the declared F32 -> FP16 cost.
    """
    if torch_module is not None and P._is_torch_tensor(x):
        torch = torch_module
        half = torch.float16
        fp16 = (base.to(half) + lora_delta(x.to(half), a.to(half), b.to(half), torch_module=torch)).to(half)
        f32 = base.to(torch.float32) + lora_delta(x.to(torch.float32), a.to(torch.float32), b.to(torch.float32),
                                                 torch_module=torch)
        return fp16, f32.to(half)
    import numpy as _np  # noqa: PLC0415

    h = _np.float16
    f = _np.float32
    fp16 = (_np.asarray(base, dtype=h) + lora_delta(_np.asarray(x, dtype=h), _np.asarray(a, dtype=h),
                                                    _np.asarray(b, dtype=h))).astype(h)
    f32 = _np.asarray(base, dtype=f) + lora_delta(_np.asarray(x, dtype=f), _np.asarray(a, dtype=f),
                                                  _np.asarray(b, dtype=f))
    return fp16, f32.astype(h)


def declared_dtype_delta(fp16_oracle: Any, f32_reference: Any, *, torch_module: Any = None) -> dict[str, Any]:
    """Measure the F32 -> FP16 difference instead of asserting a tolerance."""
    if torch_module is not None and P._is_torch_tensor(fp16_oracle):
        diff = (fp16_oracle.to(torch_module.float32) - f32_reference.to(torch_module.float32)).abs()
        total = int(diff.numel())
        return {
            "declared": "source F32 factors -> FP16 compute path",
            "elements": total,
            "max_abs": float(diff.max().item()),
            "mean_abs": float(diff.mean().item()),
            "words_differing": int(
                (fp16_oracle.contiguous().view(torch_module.int16)
                 != f32_reference.contiguous().view(torch_module.int16)).sum().item()
            ),
        }
    import numpy as _np  # noqa: PLC0415

    diff = _np.abs(_np.asarray(fp16_oracle, dtype=_np.float32) - _np.asarray(f32_reference, dtype=_np.float32))
    return {
        "declared": "source F32 factors -> FP16 compute path",
        "elements": int(diff.size),
        "max_abs": float(diff.max()) if diff.size else 0.0,
        "mean_abs": float(diff.mean()) if diff.size else 0.0,
        "words_differing": int(
            (_np.asarray(fp16_oracle, dtype=_np.float16).view(_np.uint16)
             != _np.asarray(f32_reference, dtype=_np.float16).view(_np.uint16)).sum()
        ),
    }


# ------------------------------------------------------------------ the canary
def _guarded_imports() -> dict[str, Any]:
    """Import the real runtime; fail closed instead of degrading to a mock."""
    try:
        import torch  # noqa: PLC0415
        import torch_npu  # noqa: F401, PLC0415
    except ImportError as error:
        raise RuntimeError(
            "this canary needs the real 910A runtime (torch + torch_npu); it is not a CPU/mock path"
        ) from error
    modules: dict[str, Any] = {"torch": torch}
    for name, label in (
        ("safetensors", "safetensors"),
        ("vllm.lora.request", "vllm LoRA request"),
        ("vllm.model_executor.layers.linear", "vllm linear layers"),
        ("vllm_omni.diffusion.lora.manager", "Omni DiffusionLoRAManager"),
        ("vllm_omni.diffusion.models.minimax_h3.lora", "Omni H3 LoRA module"),
    ):
        try:
            modules[name] = importlib.import_module(name)
        except ImportError as error:
            raise RuntimeError(f"cannot import {label} ({name}): this canary binds the real manager") from error
    return modules


def _check_device(torch: Any, expect_host: str) -> str:
    if socket.gethostname() != expect_host:
        raise RuntimeError(f"canary must run on {expect_host!r}, this is {socket.gethostname()!r}")
    if os.environ.get("ASCEND_RT_VISIBLE_DEVICES") != "0":
        raise RuntimeError("exactly physical device 0 must be visible")
    if torch.npu.device_count() != 1:
        raise RuntimeError(f"exactly one NPU must be visible, found {torch.npu.device_count()}")
    torch.npu.set_device(0)
    name = torch.npu.get_device_name(0)
    if name != "Ascend910A":
        raise RuntimeError(f"true 910A only, got {name!r}")
    torch.npu.matmul.allow_hf32 = False
    torch.npu.conv.allow_hf32 = False
    return name


def _build_peft_lora_model(modules: Mapping[str, Any], adapter: Path, spec: P.PikaAdapterSpec) -> Any:
    """Real ``LoRAModel`` through the same construction the deployment uses."""
    from safetensors import safe_open  # noqa: PLC0415

    lora_module = modules["vllm_omni.diffusion.models.minimax_h3.lora"]
    dtype = modules["torch"].float16
    tensors: dict[str, Any] = {}
    with safe_open(str(adapter), framework="pt", device="cpu") as checkpoint:
        # The slice inventory alone lacks original F32 dtypes/base revision.
        if set(checkpoint.keys()) != set(P._header_tensors(load_real_header(adapter))):
            raise ValueError('adapter index changed after complete header authentication')
        for key in checkpoint.keys():
            prefix, leaf, side = P.split_adapter_key(key)
            tensor = checkpoint.get_tensor(key)
            if tensor.dtype!=modules['torch'].float32 or tensor.device.type!='cpu':
                raise ValueError('exact original FP32 CPU factor required while loading')
            tensor = P.convert_tensor(leaf, side, tensor)          # fc1 B: value-first -> gate-first
            tensors[P.native_key(key)] = tensor.to(dtype)          # explicit FP16 numeric candidate
    peft_helper = _peft_helper(lora_module, spec)
    mapper = _weights_mapper(lora_module)
    kwargs: dict[str, Any] = {
        "lora_model_id": LORA_ID,
        "tensors": tensors,
        "peft_helper": peft_helper,
        "device": "cpu",
        "dtype": dtype,
    }
    if mapper is not None:
        kwargs["weights_mapper"] = mapper
    return lora_module.LoRAModel.from_lora_tensors(**kwargs)


def _peft_helper(lora_module: Any, spec: P.PikaAdapterSpec) -> Any:
    payload = P.peft_helper_dict(spec)
    if hasattr(lora_module, "PEFTHelper"):
        return lora_module.PEFTHelper.from_dict(payload)
    helper_module = importlib.import_module("vllm.lora.peft_helper")
    return helper_module.PEFTHelper.from_dict(payload)


def _weights_mapper(lora_module: Any) -> Any:
    """The deployed substitution set, as a real WeightsMapper when available."""
    if not hasattr(lora_module, "WeightsMapper"):
        return None
    return lora_module.WeightsMapper(orig_to_new_substr=dict(P.WEIGHTS_MAPPER_SUBSTR))


def _pack_fc1(lora_module: Any, lora_model: Any) -> int:
    """Pack each fused gate/up projection into two slices, gate first."""
    packer = getattr(lora_module, "_pack_h3_turbo_fc1", None)
    if packer is not None:
        packer(lora_model)
    else:  # same semantics, in case the deployment module lacks the helper
        for name, weights in tuple(lora_model.loras.items()):
            if not name.endswith(".mlp.fc1"):
                continue
            gate_b, up_b = weights.lora_b.chunk(2, dim=0)
            lora_model.loras[name] = lora_module.PackedLoRALayerWeights(
                module_name=name,
                rank=weights.rank,
                lora_alphas=[weights.lora_alpha, weights.lora_alpha],
                lora_a=[weights.lora_a, weights.lora_a],
                lora_b=[gate_b.contiguous(), up_b.contiguous()],
                scaling=[weights.scaling, weights.scaling],
            )
    return sum(1 for name in lora_model.loras if name.endswith(".mlp.fc1"))


def _audit_lora_model(lora_model: Any, spec: P.PikaAdapterSpec) -> dict[str, Any]:
    """Assert 312 modules, 52 packed fc1, and no merged qkv factor."""
    loras = lora_model.loras
    if len(loras) != EXPECTED_MODULE_COUNT:
        raise ValueError(f"built {len(loras)} LoRA modules, expected {EXPECTED_MODULE_COUNT}")
    if any(name.endswith(".attn.qkv_proj") for name in loras):
        raise ValueError("found a merged qkv_proj LoRA module; q/k/v must stay independent")
    qkv_names = [name for name in loras if name.rsplit(".", 1)[-1] in ("to_q", "to_k", "to_v")]
    if len(qkv_names) != EXPECTED_BLOCKS * 3:
        raise ValueError(f"expected {EXPECTED_BLOCKS * 3} independent q/k/v LoRA entries, got {len(qkv_names)}")
    fc1 = [name for name in loras if name.endswith(".mlp.fc1")]
    if len(fc1) != EXPECTED_FC1_COUNT:
        raise ValueError(f"expected {EXPECTED_FC1_COUNT} fc1 entries, got {len(fc1)}")
    for name in fc1:
        weights = loras[name]
        if len(weights.lora_a) != 2 or len(weights.lora_b) != 2:
            raise ValueError(f"{name} is not packed into two gate/up slices")
    ranks = {int(weights.rank) for name, weights in loras.items() if not name.endswith(".mlp.fc1")}
    if ranks != {spec.rank}:
        raise ValueError(f"LoRA ranks disagree with the derived rank {spec.rank}: {sorted(ranks)}")
    return {
        "modules": len(loras),
        "fc1_packed": len(fc1),
        "qkv_independent": len(qkv_names),
        "merged_qkv_modules": 0,
        "rank": spec.rank,
        "alpha": spec.alpha,
    }


def _qkv_source_factors(lora_model: Any, spec: P.PikaAdapterSpec) -> dict[str, Any]:
    """The three artifact factors for the canary block, kept separate."""
    wanted = {}
    for leaf in ("to_q", "to_k", "to_v"):
        name = f"{FIRST_BLOCK}.attn.{leaf}"
        candidates = [key for key in lora_model.loras if key == name or key == name.replace("transformer.", "")]
        if len(candidates) != 1:
            raise ValueError(f"expected exactly one LoRA entry for {name}, got {candidates}")
        wanted[leaf] = lora_model.loras[candidates[0]]
    return wanted


def execute(args: argparse.Namespace) -> dict[str, Any]:
    if args.expect_host not in ('ascend58','ascend88') or socket.gethostname()!=args.expect_host:
        raise RuntimeError('run only on the named approved 910A host')
    if args.base_shard_sha256!=BASE_SHA or any(f.resolve()!=f for f in (args.adapter,args.base_shard,args.out)):
        raise ValueError('expected canonical private paths and the audited FL2VA shard SHA')
    modules = _guarded_imports()
    torch = modules["torch"]
    card = _check_device(torch, args.expect_host)

    artifact_sha = require_exact_artifact(args.adapter, PIKA_ADAPTER_SHA256)
    base_sha = sha256_file(args.base_shard)
    if base_sha != args.base_shard_sha256:
        raise ValueError(f"base shard SHA256 mismatch: got {base_sha}, expected {args.base_shard_sha256}")

    header = load_real_header(args.adapter)
    audit = audit_conversion(header)
    spec = audit["spec"]

    report: dict[str, Any] = {
        "scope": CANARY_SCOPE,
        "host": socket.gethostname(),
        "card": card,
        "tp": 1,
        "artifact": args.adapter.name,
        "artifact_sha256": artifact_sha,
        "base_shard_sha256": base_sha,
        "source_dtype": SOURCE_DTYPE,
        "compute_dtype": COMPUTE_DTYPE,
        "rank": audit["rank"],
        "alpha": audit["alpha"],
        "swiglu_order": audit["swiglu_order"],
        "full_dit_executed": False,
        "runtime_weight_offload": False,
        "scope_not_deployment": True,
        "npu_test_run_by": "lead",
    }

    from safetensors import safe_open  # noqa: PLC0415
    from vllm.distributed.parallel_state import get_tp_group  # noqa: PLC0415
    from vllm.model_executor.layers.linear import QKVParallelLinear  # noqa: PLC0415
    from vllm.lora.request import LoRARequest  # noqa: PLC0415
    from vllm_omni.diffusion.distributed.parallel_state import (  # noqa: PLC0415
        destroy_distributed_env,
        init_distributed_environment,
        initialize_model_parallel,
    )
    manager_cls = modules["vllm_omni.diffusion.lora.manager"].DiffusionLoRAManager
    lora_module = modules["vllm_omni.diffusion.models.minimax_h3.lora"]
    transformer_module = importlib.import_module(
        "vllm_omni.diffusion.models.minimax_h3.minimax_h3_transformer"
    )

    store = args.out.with_name(args.out.name + ".rendezvous")
    if store.exists() or store.is_symlink():
        raise FileExistsError(store)
    init_distributed_environment(
        world_size=1, rank=0, local_rank=0, distributed_init_method=store.as_uri(), backend="hccl"
    )
    initialize_model_parallel(tensor_parallel_size=1, backend="hccl")
    if get_tp_group().world_size != 1 or torch.distributed.get_backend() != "hccl":
        raise RuntimeError("unexpected canary process group")
    torch.set_num_threads(3)
    device = torch.device("npu:0")
    dtype = torch.float16

    try:
        nn = torch.nn
        holder = nn.Module()
        holder.transformer = nn.Module()
        holder.transformer.blocks = nn.ModuleList([nn.Module()])
        block = holder.transformer.blocks[0]
        block.attn = nn.Module()
        block.attn.qkv_proj = QKVParallelLinear(
            5376, 128, 56, 56, bias=False, params_dtype=dtype, quant_config=None,
            disable_tp=True, prefix=QKV_PREFIX,
        ).to(device)
        holder.transformer.stacked_params_mapping = transformer_module.MiniMaxH3DiTModel.stacked_params_mapping
        if not holder.transformer.stacked_params_mapping:
            raise RuntimeError("the official model no longer exposes stacked_params_mapping")

        with torch.inference_mode(), safe_open(str(args.base_shard), framework="pt", device="cpu") as base:
            weight = base.get_tensor("blocks.0.attn.qkv_proj.weight")
            if tuple(weight.shape) != (21504, 5376):
                raise RuntimeError(f"wrong real native QKV layout: {tuple(weight.shape)}")
            grouped = weight.reshape(56, 3, 128, 5376).permute(1, 0, 2, 3).reshape(21504, 5376)
            block.attn.qkv_proj.weight.copy_(grouped.to(dtype))
            report["base_weight_dtype"] = str(weight.dtype).replace("torch.", "")
            del weight, grouped

        lora_model = _build_peft_lora_model(modules, args.adapter, spec)
        report["fc1_packed"] = _pack_fc1(lora_module, lora_model)
        report["adapter_audit"] = _audit_lora_model(lora_model, spec)
        source_factors = _qkv_source_factors(lora_model, spec)
        a_identical = all(
            torch.equal(source_factors["to_q"].lora_a, source_factors[leaf].lora_a)
            for leaf in ("to_k", "to_v")
        )
        report["qkv_a_source_identical"] = bool(a_identical)
        report["qkv_a_kept_separate"] = True

        # Restrict the manager binding to the three canary factors, as Turbo's
        # canary does; nothing else is claimed bound.
        retained = {}
        for leaf, weights in source_factors.items():
            retained[f"{FIRST_BLOCK}.attn.{leaf}"] = weights
        lora_model.loras = retained
        request = LoRARequest(lora_name="pika_fl2va", lora_int_id=LORA_ID, lora_path=str(args.adapter))
        helper = _peft_helper(lora_module, spec)

        holder._load_diffusion_lora_adapter = lambda **_: (lora_model, helper)
        actual_keys = frozenset(retained)
        holder._validate_diffusion_lora_binding = lambda **kw: (
            (_ for _ in ()).throw(RuntimeError("not every canary module bound"))
            if kw["bound_lora_names"] != actual_keys else None
        )
        manager = manager_cls(holder, device, dtype)

        with torch.inference_mode():
            return _compare_manager(args, report, block, retained, manager, request, device, dtype, torch)
    finally:
        destroy_distributed_env()
        if store.exists() and store.resolve()==store and store.parent==args.out.parent:
            store.unlink()


def _compare_manager(args, report, block, retained, manager, request, device, dtype, torch):
    """Compare actual inference-mode fused expand, unfused arithmetic, and full original F32 factors."""
    from safetensors import safe_open

    generator=torch.Generator(device='cpu').manual_seed(126)
    x=torch.randn((args.rows,5376),generator=generator).mul(0.05).half().to(device)
    base=block.attn.qkv_proj(x)[0].clone()
    started=time.perf_counter()
    manager.set_active_adapter(request,1.0)
    torch.npu.synchronize()
    report['bind_s']=time.perf_counter()-started
    wrappers=manager._lora_modules
    report['registered_projection_wrappers']=sorted(wrappers)
    if QKV_PREFIX not in wrappers:raise RuntimeError('real manager did not wrap the grouped QKV projection')
    bound=block.attn.qkv_proj(x)[0]
    repeat=block.attn.qkv_proj(x)[0]
    torch.npu.synchronize()
    wrapper=wrappers[QKV_PREFIX]
    if any(t.device!=device for t in (*wrapper.lora_a_stacked,*wrapper.lora_b_stacked)):
        raise RuntimeError('LoRA factors are not device resident')
    if not all(wrapper._diffusion_lora_active_slices):raise RuntimeError('a Q/K/V projection slice is inactive')
    in_place=base.clone()
    f32_all=base.float(); per_slice=[]
    def diff(y, reference):
        torch.npu.synchronize()
        return {'differing_half_words':int(y.contiguous().view(torch.int16).ne(reference.contiguous().view(torch.int16)).sum()),
                'max_abs':float((y.float()-reference.float()).abs().max())}
    with safe_open(str(args.adapter),framework='pt',device='cpu') as src:
        for i,leaf in enumerate(('to_q','to_k','to_v')):
            module=f'{FIRST_BLOCK}.attn.{leaf}'; weights=retained[module]; rank=int(weights.rank)
            A=wrapper.lora_a_stacked[i][0,0]; B=wrapper.lora_b_stacked[i][0,0]
            if A.shape[0]<rank or B.shape[1]<rank or A[rank:].count_nonzero().item() or B[:,rank:].count_nonzero().item():
                raise RuntimeError(f'{module} invalid padded slot')
            if not torch.equal(A[:rank].cpu(),weights.lora_a) or not torch.equal(B[:,:rank].cpu(),weights.lora_b):
                raise RuntimeError(f'{module} uploaded factor differs')
            lo,hi=i*7168,(i+1)*7168
            base_i=base[:,lo:hi]; out_i=bound[:,lo:hi]; buffer=x@A.T
            dest=in_place[:,lo:hi]
            torch.addmm(dest,buffer,B.T,out=dest)
            contiguous=base_i.contiguous().clone()
            torch.addmm(contiguous,buffer,B.T,out=contiguous)
            allocated=torch.addmm(base_i.contiguous(),buffer,B.T)
            separate=(base_i.contiguous() + (x@A[:rank].T)@B[:,:rank].T)
            raw=[src.get_tensor(f'transformer_blocks.0.attn.{leaf}.lora_{side}.default.weight') for side in ('A','B')]
            if any(t.dtype!=torch.float32 for t in raw):raise RuntimeError('expected original F32 oracle factors')
            orig_a,orig_b=[t.to(device) for t in raw]
            f32_all[:,lo:hi]=torch.addmm(base_i.float(),x.float()@orig_a.T,orig_b.T)
            per_slice.append({'slice':leaf,'rank':rank,'active_changes':diff(out_i,base_i)['differing_half_words'],
                              'versus_identical_strided_inplace':diff(out_i,dest),
                              'versus_zero_offset_inplace':diff(out_i,contiguous),
                              'versus_allocating_contiguous':diff(out_i,allocated),
                              'versus_unfused_half':diff(out_i,separate),
                              'dest_strides':list(dest.stride()),'dest_storage_offset':dest.storage_offset()})
    if not torch.isfinite(bound.float()).all().item() or not all(row['active_changes'] for row in per_slice):
        raise RuntimeError('nonfinite or inactive true QKV')
    report['qkv_slices']=per_slice; report['qkv_words_total']=bound.numel()
    report['same_inputs_repeated_manager']=diff(bound,repeat)
    report['dtype_delta']=declared_dtype_delta(bound,f32_all.to(dtype),torch_module=torch)
    report['dtype_delta']['basis']='fixed Half base and input; true original F32 factors/F32 compute vs FP16 manager; output rounded to Half'
    manager.set_active_adapter(None)
    restored=diff(block.attn.qkv_proj(x)[0],base)
    report['restore_matches_base']=restored['differing_half_words']==0
    report['restore_diff']=restored
    report['note_fc1']='Only full adapter packing structure (52); no fc1 numeric claim is made'
    report['passed']=(report['restore_matches_base'] and not report['same_inputs_repeated_manager']['differing_half_words']
                      and all(not row['versus_identical_strided_inplace']['differing_half_words'] for row in per_slice))
    return report


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--expect-host", required=True, help="exact leased host, e.g. ascend58")
    parser.add_argument("--adapter", required=True, type=Path)
    parser.add_argument("--base-shard", required=True, type=Path)
    parser.add_argument("--base-shard-sha256", required=True)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--rows", type=int, default=16, choices=(16, 32))
    arguments = parser.parse_args(argv)
    try:
        require_new_receipt(arguments.out)
    except (FileExistsError, NotADirectoryError, ValueError) as error:
        parser.error(str(error))
    os.umask(0o077)
    try:
        report = execute(arguments)
    except Exception as error:  # keep the receipt even on failure
        import traceback

        traceback.print_exc()
        report = {
            "passed": False,
            "scope": CANARY_SCOPE,
            "stage": "real_manager_canary",
            "error": repr(error),
            "full_dit_executed": False,
            "scope_not_deployment": True,
        }
    text = json.dumps(report, sort_keys=True, indent=2)
    with arguments.out.open("x") as handle:
        handle.write(text + "\n")
    print(text, flush=True)
    return 0 if report.get("passed") else 1


if __name__ == "__main__":
    raise SystemExit(main())