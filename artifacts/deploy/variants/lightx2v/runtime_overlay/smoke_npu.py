#!/usr/bin/env python3
"""Exercise the deployed Omni dynamic LoRA manager on one real 910A block.

This is an adapter binding / numerical canary, not a service or a complete
transformer. It uses published factors and a verified native base shard. No
fallback to premerge, CUDA Punica, or an unbound native projection is allowed.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import importlib
import json
import os
from pathlib import Path
import socket
import time

from runtime_overlay import manifest, overlay
from runtime_overlay.smoke_cpu import evaluate, EXPECTATIONS

FIRST_SHA = '0b3386565e476bfdea287e9ea9f269d036e5c649ed14bb9b4afac1dc4661bd2a'
TRANSFORMER_SHA = '56a8df4bd41033c3169ae29bfc6c7045f28faf60a3c3fcac7f290c18bd4028c7'
BLOCK = 'transformer.blocks.0'


def checked(path: Path, sha: str):
    if path.resolve() != path or not path.is_file() or manifest.digest(path) != sha:
        raise ValueError(f'exact pinned file failed: {path.name}')


def execute(args):
    import torch
    import torch_npu  # noqa: F401 -- device registration
    from safetensors import safe_open
    from vllm.lora.request import LoRARequest
    from vllm.model_executor.layers.linear import QKVParallelLinear, ColumnParallelLinear
    from vllm_omni.diffusion.lora.manager import DiffusionLoRAManager

    lora = importlib.import_module('vllm_omni.diffusion.models.minimax_h3.lora')
    pipeline = importlib.import_module('vllm_omni.diffusion.models.minimax_h3.pipeline_minimax_h3')
    checked(Path(lora.__file__).resolve(), manifest.AUDIT_DIGESTS['lora_old.py'])
    checked(Path(pipeline.__file__).resolve(), manifest.AUDIT_DIGESTS['pipeline_old.py'])
    checked(args.adapter, manifest.ARTIFACT_SHA256[args.adapter.name]); checked(args.base_shard, FIRST_SHA)
    if os.environ.get('ASCEND_RT_VISIBLE_DEVICES') != '0' or torch.npu.device_count() != 1:
        raise RuntimeError('exactly physical device 0 must be visible')
    torch.npu.set_device(0)
    if torch.npu.get_device_name(0) != 'Ascend910A':
        raise RuntimeError('true 910A canary only')
    torch.npu.matmul.allow_hf32 = False
    dev = torch.device('npu:0'); dt = torch.float16
    torch.set_num_threads(3)
    stem = 'vllm_omni.diffusion.models.minimax_h3.minimax_h3_transformer'
    trans = importlib.import_module(stem)
    checked(Path(trans.__file__).resolve(), TRANSFORMER_SHA)
    from vllm.distributed.parallel_state import get_tp_group
    from vllm_omni.diffusion.distributed.parallel_state import (
        destroy_distributed_env, init_distributed_environment, initialize_model_parallel,
    )
    store = args.out.with_name(args.out.name+'.rendezvous')
    if store.exists() or store.is_symlink():
        raise FileExistsError(store)
    init_distributed_environment(world_size=1, rank=0, local_rank=0,
                                 distributed_init_method=store.as_uri(), backend='hccl')
    initialize_model_parallel(tensor_parallel_size=1, backend='hccl')
    if get_tp_group().world_size != 1 or torch.distributed.get_backend() != 'hccl':
        raise RuntimeError('unexpected canary process group')
    overlay.install(lora, pipeline=pipeline)
    report = {'scope': 'actual_omni_dynamic_manager_two_real_projections_not_e2e', 'host': socket.gethostname(),
              'card': torch.npu.get_device_name(0), 'artifact':args.adapter.name,
              'artifact_sha256':manifest.ARTIFACT_SHA256[args.adapter.name], 'base_shard_sha256': FIRST_SHA,
              'full_dit_executed': False, 'runtime_weight_offload': False, 'tp': 1, 'scope_not_deployment':True}
    try:
        nn = torch.nn
        holder = nn.Module(); holder.transformer = nn.Module(); holder.transformer.blocks = nn.ModuleList([nn.Module()]); block = holder.transformer.blocks[0]
        q_prefix = BLOCK + '.attn.qkv_proj'; a_prefix = BLOCK + '.adaln_proj.linear'
        block.attn = nn.Module(); block.attn.qkv_proj = QKVParallelLinear(5376,128,56,56,bias=False,params_dtype=dt,quant_config=None,disable_tp=True,prefix=q_prefix).to(dev)
        holder.transformer.stacked_params_mapping = trans.MiniMaxH3DiTModel.stacked_params_mapping
        include_adaln = EXPECTATIONS[args.adapter.name]['adaln'] != 0
        if include_adaln:
            block.adaln_proj = nn.Module(); block.adaln_proj.linear = ColumnParallelLinear(2688,96768,bias=True,gather_output=False,params_dtype=dt,quant_config=None,disable_tp=True,prefix=a_prefix).to(dev)
        with torch.inference_mode(), safe_open(str(args.base_shard),framework='pt',device='cpu') as base:
            weight=base.get_tensor('blocks.0.attn.qkv_proj.weight')
            if weight.dtype != torch.bfloat16 or tuple(weight.shape)!=(21504,5376):
                raise RuntimeError('wrong real native QKV layout')
            target=block.attn.qkv_proj.weight
            target.copy_(weight.reshape(56,3,128,5376).permute(1,0,2,3).reshape(21504,5376).half())
            del weight
            if include_adaln:
                for key in ('weight','bias'):
                    getattr(block.adaln_proj.linear,key).copy_(base.get_tensor('blocks.0.adaln_proj.linear.'+key).half())
            req=LoRARequest(lora_name='turbo321',lora_int_id=101,lora_path=str(args.adapter))
            loaded, helper, flavor = pipeline.load_minimax_h3_turbo_lora(partition='fl2va',lora_request=req,lora_path=str(args.adapter),dtype=dt)
            checks=evaluate(loaded.loras,flavor,EXPECTATIONS[args.adapter.name])
            if not all(checks.values()):raise RuntimeError(f'incomplete CPU adapter load: {checks}')
            report.update(loaded_modules=len(loaded.loras),steps=flavor.denoise_steps,shift=[flavor.video_shift,flavor.audio_shift],adapter_checks=checks)
            wanted={f'{BLOCK}.attn.to_{k}' for k in ('q','k','v')}
            if include_adaln:wanted.add(a_prefix)
            # Old manager explicitly accepts both component-relative (release
            # mapper) and component-qualified logical names. Preserve the actual
            # key end-to-end, including the pipeline completeness check.
            subset = {}
            manager_keys = {}
            for name in wanted:
                candidates = [key for key in (name, name.removeprefix('transformer.')) if key in loaded.loras]
                if len(candidates) != 1:
                    raise RuntimeError(f'expected one native manager key for {name}: {candidates}; sample={list(loaded.loras)[:5]}')
                actual=candidates[0]; manager_keys[name]=actual; subset[name]=loaded.loras[actual]
            actual_keys = frozenset(manager_keys.values())
            loaded.loras = {manager_keys[k]:v for k,v in subset.items()}
            report['manager_keys'] = manager_keys
            # Install through the real manager, only for the two retained canary modules.
            holder._load_diffusion_lora_adapter=lambda **_: (loaded,helper)
            holder._validate_diffusion_lora_binding=lambda **kw: (_ for _ in ()).throw(RuntimeError('not every canary module bound')) if kw['bound_lora_names']!=actual_keys else None
            manager = DiffusionLoRAManager(holder,dev,dt)
            rng = torch.Generator(device='cpu').manual_seed(321)
            x= torch.randn((args.rows,5376),generator=rng).mul(.05).half().to(dev)
            a= torch.randn((4,2688),generator=rng).mul(.05).half().to(dev) if include_adaln else None
            q_base=block.attn.qkv_proj(x)[0].clone(); a_base=block.adaln_proj.linear(a)[0].clone() if include_adaln else None
            before=time.perf_counter(); manager.set_active_adapter(req,1.0); torch.npu.synchronize(); report['bind_s']=time.perf_counter()-before
            wrappers=manager._lora_modules; report['registered_projection_wrappers']=sorted(wrappers)
            if q_prefix not in wrappers or (include_adaln and a_prefix not in wrappers):raise RuntimeError('wrong manager wrappers')
            q=block.attn.qkv_proj(x)[0]; a_result=block.adaln_proj.linear(a)[0] if include_adaln else None
            def diff(out, baseline, inp, name, keys, width):
                wrapper = wrappers[name]
                if any(t.device!=dev for t in (*wrapper.lora_a_stacked,*wrapper.lora_b_stacked)):
                    raise RuntimeError(f'{name} factors are not device-resident')
                if not all(wrapper._diffusion_lora_active_slices):raise RuntimeError(f'{name} partially inactive')
                expected=baseline.clone(); max_fused=0; max_unfused=0; fused_mismatch=0; unpadded_mismatch=0
                for i,k in enumerate(keys):
                    w=subset[k]; ra=w.rank
                    Aa = wrapper.lora_a_stacked[i][0,0]; Bb=wrapper.lora_b_stacked[i][0,0]
                    if Aa.shape[0]<ra or Bb.shape[1]<ra or Aa[ra:].count_nonzero().item() or Bb[:,ra:].count_nonzero().item():raise RuntimeError(f'{name} padded tails not zero')
                    if not torch.equal(Aa[:ra].cpu(), w.lora_a) or not torch.equal(Bb[:,:ra].cpu(), w.lora_b):raise RuntimeError(f'{name} factor upload differs')
                    lo,hi=i*width,(i+1)*width; b=baseline[:,lo:hi]; o=out[:,lo:hi]
                    h=inp @ Aa.T; fused=torch.addmm(b,h,Bb.T); unfused=(b + (inp @ Aa[:ra].T) @ Bb[:,:ra].T)
                    expected[:,lo:hi]=fused
                    max_fused=max(max_fused,(o.float()-fused.float()).abs().max().item())
                    max_unfused=max(max_unfused,(o.float()-unfused.float()).abs().max().item())
                    fused_mismatch+=int((o.contiguous().view(torch.int16)!=fused.contiguous().view(torch.int16)).sum().item())
                    unpadded_mismatch+=int((o.contiguous().view(torch.int16)!=unfused.contiguous().view(torch.int16)).sum().item())
                changed=int((out.contiguous().view(torch.int16)!=baseline.contiguous().view(torch.int16)).sum().item())
                if not torch.isfinite(out.float()).all().item() or not changed:raise RuntimeError(f'{name} inactive/nonfinite')
                return {'output_values':out.numel(),'changed_vs_disabled':changed,'wrapper':type(wrapper).__name__,
                        'resident_padded_rank':wrapper.lora_a_stacked[0].shape[-2],
                        'rank_values':[subset[k].rank for k in keys], 'match_same_padded_fused_words':out.numel()-fused_mismatch,
                        'max_abs_vs_same_padded_fused':max_fused,'different_vs_unpadded_two_gemms_words':unpadded_mismatch,
                        'max_abs_vs_unpadded_two_gemms':max_unfused}
            report['qkv']=diff(q,q_base,x,q_prefix,[f'{BLOCK}.attn.to_{k}' for k in ('q','k','v')],7168)
            if include_adaln:report['adaln']=diff(a_result,a_base,a,a_prefix,[a_prefix],96768)
            manager.set_active_adapter(None)
            restored_fused = torch.equal(block.attn.qkv_proj(x)[0],q_base)
            restored_a = torch.equal(block.adaln_proj.linear(a)[0],a_base) if include_adaln else True
            report.update(passed=bool(restored_fused and restored_a and report['qkv']['max_abs_vs_same_padded_fused']==0 and (not include_adaln or report['adaln']['max_abs_vs_same_padded_fused']==0)), restore_matches={'qkv':bool(restored_fused),'adaln':bool(restored_a)})
            return report
    finally:
        report['overlay_restored'] = bool(overlay.uninstall()['uninstalled'])
        destroy_distributed_env()
        if store.exists() and store.resolve() == store and store.parent == args.out.parent:
            store.unlink()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--expect-host',required=True,choices=('ascend88',))
    p.add_argument('--adapter',required=True,type=Path); p.add_argument('--base-shard',required=True,type=Path)
    p.add_argument('--out',required=True,type=Path); p.add_argument('--rows',type=int,default=16,choices=(16,32))
    a=p.parse_args()
    if socket.gethostname()!=a.expect_host or a.out.resolve()!=a.out or a.out.exists() or a.out.is_symlink():p.error('exact leased host and a new private receipt are required')
    os.umask(0o077)
    try: report=execute(a)
    except Exception as e:
        import traceback
        traceback.print_exc(); report={'passed':False,'stage':'real_manager_canary','error':repr(e),'full_dit_executed':False}
    s=json.dumps(report,sort_keys=True,indent=2)
    with a.out.open('x') as f:f.write(s+'\n')
    print(s,flush=True)
    return 0 if report['passed'] else 1


if __name__=='__main__':
    raise SystemExit(main())
