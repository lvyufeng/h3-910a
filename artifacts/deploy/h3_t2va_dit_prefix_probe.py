"""Compare live T2VA conditions across the R124 DiT front and block 0.

Diagnostic only: load the original front and block-0 parameters, not a
shortened generation model. Preserve TP2 + USP4, original FP32 exceptions and
all seven Half checks in the observed prefix. Never save activation tensors.
"""
from __future__ import annotations

from contextlib import ExitStack
import hashlib
import itertools
import json
from pathlib import Path
from types import SimpleNamespace

FRAMES, HEIGHT, WIDTH, FPS, SEED = 107, 480, 864, 24, 42
REF = Path("/tmp/h3_align12401")
SOURCE_PINS = {
    "h3_replay123/transformer.py": "5d94ba09216e3f4dce121cebbf50c960b9ddf47882fb325baffbab4c47a4fe0b",
    "fp32_patch_residual_guard123.py": "aeb45fca4baaf271feb569f8a3f61820ba8c516f24fa1a50f85eef8fe72d848f",
    "fp32_time_residual_guard123.py": "8e0b519cd9d3fa824a8d6d1c515402d03ae6dbce9660d0827c73039aa61ed9e8",
    "npu_half_nan_compat124.py": "425b31ed105dc490a2d9817a3769fa6a1c9f337bb21c63656cfc6c39eb0c4252",
}
ATTENTION_PINS = {
    "fa910a": "937671efa50e20ce57c94477946d89e69b6c5e82d905ba41e5d5a203508853f1",
    "h3_910a_attn": "0318c291ed0be42b5820f45b567a5f05429a8d8551e3efb419baddcef1d07859",
}
CONFIG_SHA = "f619093a231fcfbcc3d035bec26c50ad864e7331a500d5c519f5045dc1e50458"
INDEX_SHA = "fb457a26ffa6294660e249b0ddd03a337f2e5393f770b5c34c8b8f90a29a7efb"


def digest(torch, value):
    return hashlib.sha256(value.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()


def compare(torch, a, b):
    if a.shape != b.shape or a.dtype != b.dtype:
        raise ValueError("Compare matching boundaries only")
    x, y = a.double(), b.double()
    if not bool(torch.isfinite(x).all() and torch.isfinite(y).all()):
        raise FloatingPointError("Nonfinite value at DiT prefix output")
    delta = y - x
    denom = float(x.norm())
    return {"shape": list(a.shape), "dtype": str(a.dtype), "sha_equal": digest(torch, a) == digest(torch, b),
            "max_abs_delta": float(delta.abs().max()), "relative_l2": float(delta.norm()) / denom if denom else None}


def run_prefix(torch, pipeline, device, live_values, trace, *, fa_cache):
    """Called on all eight leased ranks by the conditioning probe before exit."""
    import sys

    from safetensors import safe_open
    from vllm_omni.diffusion.attention.backends import fa910a, h3_910a_attn
    from vllm_omni.diffusion.config import set_current_diffusion_config
    from vllm_omni.diffusion.data import AttentionConfig, AttentionSpec, DiffusionParallelConfig, OmniDiffusionConfig, TransformerConfig
    from vllm_omni.diffusion.distributed.sp_plan import SequenceParallelConfig, get_sp_plan_from_model
    from vllm_omni.diffusion.forward_context import get_forward_context, set_forward_context
    from vllm_omni.diffusion.hooks.sequence_parallel import apply_sequence_parallel

    with trace.span("dit.verify_sources"):
        for rel, expected in SOURCE_PINS.items():
            assert hashlib.sha256((REF / rel).read_bytes()).hexdigest() == expected, rel
        for backend in (fa910a, h3_910a_attn):
            name = backend.__name__.rsplit(".", 1)[-1]
            assert hashlib.sha256(Path(backend.__file__).read_bytes()).hexdigest() == ATTENTION_PINS[name], name
    sys.path.insert(0, str(REF))
    from fp32_patch_residual_guard123 import install_patch_projection_guard123
    from fp32_time_residual_guard123 import install_time_projection_guard123
    from h3_replay123 import transformer as ref
    from npu_half_nan_compat124 import ieee_nonfinite_masks

    assert Path(ref.__file__).resolve() == REF / "h3_replay123/transformer.py"
    transformer = Path.home() / "models/MiniMax-H3/FL2VA/transformer"
    config, index = [(transformer / name).read_bytes() for name in ("config.json", "model.safetensors.index.json")]
    assert hashlib.sha256(config).hexdigest() == CONFIG_SHA and hashlib.sha256(index).hexdigest() == INDEX_SHA
    arch = json.loads(config)
    assert arch["num_layers"] == 50
    parallel = DiffusionParallelConfig(tensor_parallel_size=2, sequence_parallel_size=4,
                                      ulysses_degree=4, ring_degree=1)
    od = OmniDiffusionConfig(model=str(transformer.parent), model_class_name="MiniMaxH3Pipeline", dtype=torch.float16,
                             tf_model_config=TransformerConfig.from_dict(dict(arch, num_layers=1)), parallel_config=parallel,
                             diffusion_attention_config=AttentionConfig(default=AttentionSpec(backend="TORCH_SDPA")), num_gpus=8)
    with trace.span("dit.construct"), set_current_diffusion_config(od), set_forward_context(omni_diffusion_config=od), torch.device("cpu"):
        model = ref.MiniMaxH3DiTModel(od)
        # Do not call the full model forward or load the unused output head.
        del model.final_layer
    block = model.blocks[0]
    assert len(model.blocks) == 1 and block.attn.num_heads == 28
    selected = {name for name, _ in model.named_parameters()} | {name for name, _ in model.named_buffers()}
    mapping = json.loads(index)["weight_map"]

    def weights():
        for filename in sorted({mapping[name] for name in selected}):
            with safe_open(str(transformer / filename), framework="pt", device="cpu") as handle:
                for name in sorted(selected):
                    if mapping[name] == filename:
                        yield name, handle.get_tensor(name)

    with trace.span("dit.load_weights"):
        assert model.load_weights(weights()) == selected
        model.post_load_weights()
    with trace.span("dit.place_weights", fence=True):
        model.eval().to(device)
    guards = install_patch_projection_guard123(model) + install_time_projection_guard123(model)
    checked = []

    def check_output(name):
        def hook(_module, _args, value):
            with trace.span(f"half_check.{name}"):
                value = value[0] if isinstance(value, tuple) else value
                assert value.dtype == torch.float16, name
                nan, plus, minus = ieee_nonfinite_masks(value)
                if int((nan | plus | minus).sum(dtype=torch.int32)) or int((value.abs() == 65504).sum(dtype=torch.int32)):
                    raise FloatingPointError(f"Half range failure at {name}")
                checked.append(name)
        return hook

    results = []
    noise_hashes = set()
    snapshots = {}
    ctx = SimpleNamespace(device=device)
    ctx._initial_noise = lambda **kwargs: pipeline.MiniMaxH3Pipeline._initial_noise(ctx, **kwargs)

    def remember(name):
        def observe(value):
            value = value[0] if isinstance(value, tuple) else value
            snapshots[name] = value.detach().cpu().contiguous()
        return observe

    # Only a process-private cache location changes. The build, tiling, mask,
    # kernel and original backend fallback remain the pinned implementations.
    if getattr(fa910a, "_CACHE"):
        raise RuntimeError("Expected a fresh attention cache in this private process")
    with ExitStack() as stack, set_current_diffusion_config(od), set_forward_context(omni_diffusion_config=od), torch.inference_mode():
        old_cache = fa910a._KERNEL_DIR
        fa910a._KERNEL_DIR = str(fa_cache)
        stack.callback(setattr, fa910a, "_KERNEL_DIR", old_cache)
        targets = [(name, layer) for name, layer in model.named_modules()
                   if name.endswith((".qkv_proj", ".mlp.fc1", ".adaln_proj.linear"))]
        assert len(targets) == 7
        for name, layer in targets:
            stack.callback(layer.register_forward_hook(check_output(name)).remove)

        for name in ("video_patch_proj", "audio_patch_proj", "condition_proj", "token_refiner", "time_embedder"):
            detail = remember(name) if name in ("condition_proj", "token_refiner") else None
            trace.watch(stack, getattr(model, name), "forward", name, fence=True, observe=detail)
        trace.watch(stack, block.attn.attention.parallel_strategy, "pre_attention", "block0.ulysses_in", fence=True)
        trace.watch(stack, block.attn.attention.parallel_strategy, "post_attention", "block0.ulysses_out", fence=True)
        trace.watch(stack, h3_910a_attn.H3910AAttentionImpl, "_matmul_attention", "attention.dense", fence=True)
        trace.watch(stack, fa910a, "_build", "attention.fa_cache_lookup_or_build")
        trace.watch(stack, fa910a, "flash_attention_910a", "attention.fa", fence=True)
        trace.watch(stack, block, "forward", "block0", fence=True)
        with trace.span("dit.configure_sp"):
            apply_sequence_parallel(model, SequenceParallelConfig(ulysses_degree=4, ring_degree=1), get_sp_plan_from_model(model))
            get_forward_context().sp_plan_hooks_applied = True

        planner = pipeline.MINIMAX_H3_SHAPE_PLANNER
        for call, (label, _, hidden) in enumerate(live_values):
            trace.case = f"{call}:{label}"
            snapshots.clear()
            with trace.span("case.barrier", fence=True):
                torch.distributed.barrier()
            with trace.span("dit.prepare_inputs", fence=True):
                data = pipeline.MiniMaxH3Pipeline._build_denoise_inputs(
                    ctx, task="t2va", text_embeddings=hidden.to(device),
                    text_tags=torch.ones(5, dtype=torch.long), seed=SEED,
                    latent_t=planner.video_latent_t(FRAMES), latent_h=HEIGHT // 16, latent_w=WIDTH // 16,
                    audio_t=planner.audio_latent_t(FRAMES / FPS), num_frames=FRAMES,
                    num_steps=49, video_shift=12.0, audio_shift=3.0, base_schedule=None,
                    visual_condition=None, visual_condition_shape=None, audio_condition=None, ref_audio_t=None)
            branch = data["branch"]
            assert (branch.seq_len, branch.used_len) == (13376, 13321)
            assert len(data["sigmas_video"]) == len(data["sigmas_audio"]) == 50
            with trace.span("dit.noise_fingerprint"):
                noise = (digest(torch, data["video_rows"]), digest(torch, data["audio_rows"]))
                noise_hashes.add(noise)
                trace.emit("dit.noise_fingerprint", "sample", sha256=noise)
            tv, ta = 1.0 - data["sigmas_video"][0], 1.0 - data["sigmas_audio"][0]
            with trace.span("dit.packed_kwargs", fence=True):
                fk = branch.forward_kwargs(video_rows=data["video_rows"], audio_rows=data["audio_rows"],
                                           t_video=tv, t_audio=ta, imgvid_cond_timestep=max(tv, 0.999),
                                           audio_ref_cond_timestep=max(ta, 1.0))
            refiner, packed = fk["refiner_packed_seq_params"], fk["packed_seq_params"]
            checked.clear()
            text_pos = fk["text_pos_info"]["position_ids"].to(device)
            video_pos = fk["img_pos_info"]["position_ids"].to(device)
            with trace.span("dit.embed", fence=True):
                embed, t_emb = model._embed(
                    x=fk["x"], audio_x=fk["audio_x"], text_embeddings_selected=fk["prompt_embeds"],
                    unique_timesteps=fk["unique_timesteps"].view(-1).to(device), img_pos=video_pos,
                    audio_pos=fk["audio_pos_info"]["position_ids"].to(device), text_pos=text_pos,
                    refiner_cu_seqlens=refiner["cu_seqlens_q"], refiner_max_seqlen=refiner["max_seqlen_q"],
                    seq_len=branch.seq_len, device=device)
            with trace.span("dit.front_sample"):
                sample = video_pos[::128].contiguous()
                snapshots["text_packed"] = embed.index_select(0, text_pos).cpu().contiguous()
                snapshots["video_before_block0"] = embed.index_select(0, sample).cpu().contiguous()
            with trace.span("dit.rope_and_sp_prepare", fence=True):
                combined = fk["inverse_indices"].view(-1).long() * ref.MINIMAX_H3_ADALN_MODALITY_NUM + fk["token_tags"].clamp(min=0)
                hidden_sp, rope_sp, indices_sp = model.sp_prepare(embed, model.rope(fk["img_position_ids"]), combined)
            assert hidden_sp.shape[0] * 4 == branch.seq_len
            hidden_sp = block(hidden_sp, t_emb=t_emb, combined_indices=indices_sp, rope_freqs=rope_sp,
                              cu_seqlens=packed["cu_seqlens_q"], max_seqlen=branch.used_len, packed_total=branch.seq_len)
            with trace.span("dit.sp_gather", fence=True):
                gathered = model.sp_gather(hidden_sp)
            with trace.span("dit.block0_sample"):
                snapshots["video_after_block0"] = gathered.index_select(0, sample).cpu().contiguous()
                assert len(set(checked)) == len(checked) == 7
                results.append((label, dict(snapshots)))
                if call:
                    trace.emit("dit.block0_sample", "comparison", compared_to="0:A", different_subject=label != "A",
                               metrics={key: compare(torch, results[0][1][key], value) for key, value in snapshots.items()})
            del data, fk, embed, t_emb, hidden_sp, gathered
    assert len(noise_hashes) == 1
    pairs = [{"indexes": [i, j], "different_subject": a[0] != b[0],
              "boundaries": {key: compare(torch, a[1][key], b[1][key]) for key in a[1]}}
             for (i, a), (j, b) in itertools.combinations(enumerate(results), 2)]
    # Repeated media inputs can still exhibit native NPU numerical variation;
    # report it instead of assigning it to text or hiding the result on assert.
    return {"scope": __doc__, "loaded_blocks": [0], "full_DiT_evaluations": 0,
            "first_block_calls": len(results), "strict_half_checks_per_call": 7, "identical_noise": True,
            "guards": guards, "pairs": pairs, "trace_synchronizes": True, "clean_benchmark": False,
            "peak_allocated_bytes_process": torch.npu.max_memory_allocated(device)}
