"""Opt-in Larry v4 activation bypass for the native Omni TP projection ABI.

Does NOT call FlashGen's filename/rank/schedule loader, merge weights, replace a
sampler, or enable a service. Base forward and its collectives remain unchanged.
Row-parallel LoRA gathers input columns before the full A GEMM: this is deliberate
and bandwidth-expensive, but avoids silently replacing full-A rounding with a
rank-space all-reduce. No claim of bitwise equivalence to upstream BF16 is made
for the explicitly acknowledged FP16 NPU candidate.
"""
from __future__ import annotations
from dataclasses import dataclass, field
import inspect
from pathlib import Path
from typing import Any

from community_contract import LARRY, adapter_pairs, native_specs, validate_header
from prepare_community import container, whole_file_pin


@dataclass(frozen=True)
class TPContext:
    """Existing verified group only; this module never creates a process group."""
    ranks: tuple[int, ...]
    rank: int
    topology_receipt: str
    coordinator: Any = field(default=None, repr=False, compare=False)

    def validate(self):
        if not self.ranks or len(set(self.ranks)) != len(self.ranks) or not 0 <= self.rank < len(self.ranks):
            raise ValueError("Invalid explicit TP rank map")
        if len(self.ranks) > 1:
            group = self.coordinator
            if not self.topology_receipt or group is None:
                raise ValueError("TP>1 requires an existing coordinator and explicit verified topology receipt")
            if (tuple(group.ranks), group.world_size, group.rank_in_group) != (self.ranks, len(self.ranks), self.rank):
                raise ValueError("Live TP coordinator differs from the declared topology")
            if getattr(group, "rank", self.ranks[self.rank]) != self.ranks[self.rank] or not callable(group.all_gather):
                raise ValueError("TP coordinator global-rank/all_gather contract differs")

    @property
    def size(self):
        return len(self.ranks)

    def gather_input(self, x):
        self.validate()
        return x if self.size == 1 else self.coordinator.all_gather(x, dim=-1)


@dataclass(frozen=True)
class ProjectionPlan:
    module: str
    role: str
    input_size: int
    output_size: int
    rank: int
    parts: tuple[int, ...]
    tp_rank: int
    tp_size: int

    @property
    def output_rows(self):
        if self.role in ("row", "adaln"):
            return tuple(range(self.output_size))
        rows = []
        offset = 0
        for width in self.parts:
            local = width // self.tp_size
            rows.extend(range(offset + self.tp_rank * local, offset + (self.tp_rank + 1) * local))
            offset += width
        return tuple(rows)

    @property
    def local_weight_shape(self):
        if self.role == "row":
            return self.output_size, self.input_size // self.tp_size
        return self.output_size // self.tp_size, self.input_size


def projection_plan(name, tp):
    tp.validate()
    pair = adapter_pairs().get(name + ".weight")
    if pair is None:
        raise ValueError(f"Not an exact pinned Larry v4 target: {name}")
    out, inp = native_specs()[name + ".weight"][1]
    if name.endswith(".attn.qkv_proj"):
        role, parts = "qkv", (out // 3,) * 3
    elif name.endswith(".mlp.fc1"):
        role, parts = "fc1", (out // 2,) * 2
    elif name.endswith((".attn.out_proj", ".mlp.fc2")):
        role, parts = "row", (out,)
    elif name.endswith("adaln_proj.linear"):
        role, parts = "adaln", (out,)
    else:
        raise ValueError("Unsupported pinned target")
    if any(width % tp.size for width in parts) or inp % tp.size:
        raise ValueError("TP does not divide the release dimensions")
    return ProjectionPlan(name, role, inp, out, pair["rank"], parts, tp.rank, tp.size)


def validate_native_projection(module, plan):
    expected_class = {"qkv": "QKVParallelLinear", "fc1": "MergedColumnParallelLinear",
                      "row": "RowParallelLinear", "adaln": "ColumnParallelLinear"}[plan.role]
    names = {cls.__name__ for cls in type(module).__mro__}
    if expected_class not in names:
        raise ValueError(f"{plan.module}: expected {expected_class}, got {type(module).__name__}")
    if getattr(module, "quant_config", None) is not None or type(getattr(module, "quant_method", None)).__name__ != "UnquantizedLinearMethod":
        raise ValueError("Only verified nonquantized native base projections are supported")
    if (module.tp_rank, module.tp_size) != (plan.tp_rank, plan.tp_size):
        raise ValueError("Projection TP shard differs from explicit topology")
    if (module.input_size, module.output_size) != (plan.input_size, plan.output_size):
        raise ValueError("Projection global dimensions differ from pinned release")
    if tuple(module.weight.shape) != plan.local_weight_shape:
        raise ValueError("Projection physical weight shape differs from its native TP shard")
    if not isinstance(getattr(module, "return_bias", None), bool):
        raise ValueError("Native return_bias ABI must be explicit")
    if getattr(module, "skip_bias_add", False):
        raise ValueError("Deferred bias is not the pinned H3 projection path")
    if plan.role == "row":
        if module.input_is_parallel is not True or module.reduce_results is not True:
            raise ValueError("Row projection must accept local input and reduce its base output exactly once")
    else:
        if module.gather_output is not (plan.role == "adaln"):
            raise ValueError("Unexpected output gather contract")
        if plan.role in ("qkv", "fc1") and tuple(module.output_sizes) != plan.parts:
            raise ValueError("Fused TP partition widths/order differ from the pinned H3 topology")
    if plan.role != "adaln" and getattr(module, "bias", None) is not None:
        raise ValueError("Pinned QKV/out/MLP base does not have bias")
    if plan.role == "adaln" and tuple(module.bias.shape) != (plan.output_size // plan.tp_size,):
        raise ValueError("AdaLN bias shard shape differs")
    if hasattr(module, "_larry_v4_bypass"):
        raise ValueError("Larry bypass already installed on this projection")
    inspect.signature(module.forward).bind(object())


class TorchOps:
    """Lazy import: metadata and NumPy tests do not need torch on the client."""
    def __init__(self):
        import torch
        self.torch = torch

    def linear(self, x, weight):
        return self.torch.nn.functional.linear(x, weight)

    def take_rows(self, x, rows):
        index = self.torch.tensor(rows, dtype=self.torch.long, device=x.device)
        return x.index_select(0, index).contiguous()

    def check_device(self, tensor):
        if tensor.device.type in ("npu", "privateuseone") and tensor.device.index != self.torch.npu.current_device():
            raise ValueError("Current NPU device changed after resident bypass preparation")

    def contiguous(self, x):
        return x.contiguous()

    def cast_input(self, x, a):
        if x.dtype not in (a.dtype, self.torch.float32):
            raise ValueError("Input must use the declared LoRA operand dtype or native FP32 residual dtype")
        return x.to(dtype=a.dtype)

    def add(self, output, delta):
        if output.dtype not in (delta.dtype, self.torch.float32):
            raise ValueError("Unexpected base output dtype; no implicit BF16/FP16 conversion")
        return output + delta.to(dtype=output.dtype)


@dataclass
class ProjectionBinding:
    module: Any
    original: Any
    replacement: Any
    plan: ProjectionPlan
    a: Any = field(repr=False)
    b: Any = field(repr=False)
    hits: int = 0
    input_cast_hits: int = 0
    restored: bool = False

    def restore(self):
        if self.restored:
            raise RuntimeError("Projection already restored")
        if self.module.forward is not self.replacement or getattr(self.module, "_larry_v4_bypass", None) is not self:
            raise RuntimeError("Projection forward changed while Larry bypass was installed")
        self.module.forward = self.original
        delattr(self.module, "_larry_v4_bypass")
        self.restored = True
        return {"module": self.plan.module, "hits": self.hits, "input_cast_hits": self.input_cast_hits, "restored": True}


def _attach(module, a, b, plan, tp, ops):
    """Internal prevalidated primitive; full-release installer validates pins."""
    validate_native_projection(module, plan)
    if tuple(a.shape) != (plan.rank, plan.input_size) or tuple(b.shape) != (plan.output_size, plan.rank):
        raise ValueError("A/B factor dimensions differ from the pinned target")
    if a.device != module.weight.device or b.device != a.device or a.dtype != module.weight.dtype or b.dtype != a.dtype:
        raise ValueError("Base and already-resident A/B operands must match dtype/device; no runtime CPU weight offload")
    local_b = b if plan.role in ("row", "adaln") else ops.take_rows(b, plan.output_rows)
    original = module.forward
    binding = ProjectionBinding(module, original, None, plan, a, local_b)

    def forward(x):
        tp.validate()
        ops.check_device(a)
        if x.device != a.device:
            raise ValueError("Input device differs from the prepared resident LoRA")
        # The base call performs its original bias and collective once. Never
        # replace its weight, quant_method or TP communication implementation.
        base = original(x)
        if module.return_bias:
            if not isinstance(base, tuple) or len(base) != 2:
                raise ValueError("Native tuple-return ABI changed")
            output, bias = base
            if bias is not None:
                raise ValueError("Pinned skip_bias_add=False path must return bias=None")
        else:
            output, bias = base, None
        lora_input = tp.gather_input(ops.contiguous(x)) if plan.role == "row" else x
        if lora_input.shape[-1] != plan.input_size:
            raise ValueError("Gathered/replicated activation width differs from global A input")
        if lora_input.dtype != a.dtype:
            binding.input_cast_hits += 1
        lora_input = ops.cast_input(lora_input, a)
        # Two true activation-space matmuls. Do not materialize B@A or W_eff.
        delta = ops.linear(ops.linear(lora_input, a), local_b)
        if tuple(delta.shape) != tuple(output.shape):
            raise ValueError("LoRA delta shape differs from native base output")
        result = ops.add(output, delta)
        binding.hits += 1
        return (result, bias) if module.return_bias else result

    binding.replacement = forward
    module.forward = forward
    module._larry_v4_bypass = binding
    return binding


def _torch_factors(path, pair, module, dtype):
    import torch
    from safetensors import safe_open
    with safe_open(str(path), framework="pt", device="cpu") as checkpoint:
        a = checkpoint.get_tensor(pair["a"])
        b = checkpoint.get_tensor(pair["b"])
    # Check conversion on CPU, not configured NPU isfinite (known identity bug).
    for tensor in (a, b):
        if not bool(torch.isfinite(tensor.float()).all()) or (dtype == torch.float16 and float(tensor.float().abs().max()) > 65504):
            raise ValueError("Nonfinite or FP16-overflow LoRA factor; clipping is forbidden")
    return (a.to(device=module.weight.device, dtype=dtype).contiguous(),
            b.to(device=module.weight.device, dtype=dtype).contiguous())


@dataclass
class BypassInstallation:
    bindings: list[ProjectionBinding]
    caches: list[tuple[Any, str, Any]]
    receipt: dict
    restored: bool = False

    def restore(self):
        if self.restored:
            raise RuntimeError("Installation already restored")
        # Fail before partial restore if somebody else changed any patched slot.
        for b in self.bindings:
            if b.module.forward is not b.replacement or getattr(b.module, "_larry_v4_bypass", None) is not b:
                raise RuntimeError("A patched projection changed before restore")
        for owner, attribute, _ in self.caches:
            if getattr(owner, attribute) is not None:
                raise RuntimeError("AdaLN cache changed during isolated bypass")
        stats = [binding.restore() for binding in reversed(self.bindings)]
        for owner, attribute, cache in reversed(self.caches):
            if getattr(owner, attribute) is not None:
                raise RuntimeError("AdaLN cache changed during isolated bypass")
            if cache is not None and callable(getattr(cache, "clear", None)):
                cache.clear()
            setattr(owner, attribute, cache)
        self.restored = True
        return {"restored": True, "projections": stats, "total_hits": sum(s["hits"] for s in stats)}


def install(model, artifact, *, tp: TPContext, alias, precision, acknowledge_fp16_candidate=False):
    """Bind all 259 adapters on an already-loaded native model.

    Call in the dedicated inference process after base loading/device placement,
    before any request; never move/offload/re-shard that model while installed.
    Caller explicitly owns sampling (no FlashGen or filename fallback).
    """
    import torch
    if alias != LARRY.alias or precision not in ("fp16-candidate", "bf16-reference"):
        raise ValueError("Explicit Larry alias and precision lane required")
    tp.validate()
    whole_file_pin(artifact, size=LARRY.size, digest=LARRY.sha256)
    header, _ = container(artifact)
    validate_header(header, LARRY)
    if getattr(getattr(model, "arch", None), "pdd_steps", 0) or getattr(model, "use_adaln_curves", False):
        raise ValueError("PDD/pruned/curve bases are not the unmodified full Larry baseline")
    dtype = torch.float16 if precision == "fp16-candidate" else torch.bfloat16
    planned = []
    for key, pair in sorted(adapter_pairs().items()):
        name = key[:-len(".weight")]
        module = model.get_submodule(name)
        plan = projection_plan(name, tp)
        validate_native_projection(module, plan)
        if module.weight.dtype != dtype or module.weight.device.type == "cpu":
            raise ValueError("Base must be already resident in the declared compute lane")
        if module.weight.device.type in ("npu", "privateuseone"):
            if precision != "fp16-candidate" or not acknowledge_fp16_candidate:
                raise ValueError("910A bypass requires explicit acknowledgement of the FP16 numerical candidate")
            if module.weight.device.index != torch.npu.current_device():
                raise ValueError("Prepared model device must remain the current NPU launch device")
        planned.append((module, plan, pair))
    device = planned[0][0].weight.device
    if any(module.weight.device != device for module, _, _ in planned):
        raise ValueError("Every base projection must be resident on this rank's same device")
    bindings, caches = [], []
    ops = TorchOps()
    try:
        # Disable every cache path that could return old baseline AdaLN values
        # without executing a newly patched projection; no per-step weight hook.
        owners = [(model, "adaln_cache")]
        owners += [(model.get_submodule(plan.module.rsplit(".linear", 1)[0]), "_adaln_cache")
                   for _, plan, _ in planned if plan.role == "adaln"]
        for owner, attribute in owners:
            if hasattr(owner, attribute):
                cache = getattr(owner, attribute)
                if cache is not None and callable(getattr(cache, "clear", None)):
                    cache.clear()
                caches.append((owner, attribute, cache))
                setattr(owner, attribute, None)
        for module, plan, pair in planned:
            a, b = _torch_factors(artifact, pair, module, dtype)
            bindings.append(_attach(module, a, b, plan, tp, ops))
    except BaseException:
        for binding in reversed(bindings):
            binding.restore()
        for owner, attribute, cache in reversed(caches):
            setattr(owner, attribute, cache)
        raise
    return BypassInstallation(bindings, caches, {
        "alias": alias, "artifact_sha256": LARRY.sha256, "projection_count": len(bindings),
        "rank64": 208, "rank16_adaln": 51, "precision": precision,
        "tp_ranks": list(tp.ranks), "tp_rank": tp.rank, "topology_receipt": tp.topology_receipt,
        "base_weights_modified": False, "runtime_cpu_weight_offload": False,
        "row_lora_communication": "all_gather input columns before full A GEMM; no rank-space all_reduce",
        "sampler_modified": False, "native_flashgen_loader_used": False,
        "reference_bf16_bitwise_identity_claimed": False,
        "capacity_and_latency_measured": False, "service_enabled": False,
    })
