#!/usr/bin/env python3
"""Install/execute Larry v4's existing native integration on a private worker.

Only applies to all-eight-card Ascend910A on the exact approved ascend58
scratch snapshot. Setup (source-only) and request execution are separate.
Denoising always calls the pinned Larry dual-clock bridge; nothing falls back
to native x0 Euler, Turbo, a merged adapter, or a conditional branch.
"""
from __future__ import annotations

import atexit
import hashlib
import inspect
import json
import os
from pathlib import Path
import shutil
import socket

import community_contract as C
import larry_bypass as B
import larry_native_denoise as N
import larry_omni_request as O
import larry_private_runtime as R

BASE=Path('/home')
SOURCE=BASE/'h3-variants-437-copied-runtime'
TARGET=BASE/'h3-variants-324-larry-runtime'
CONTROL=BASE/'h3-variants-324-larry-control'
RUN=BASE/'h3-variants-324-larry-run'
ARTIFACT=BASE/'h3-variants-437-extra-stage/larry/minimax_h3_turbo_v4_step600_ema.safetensors'
PIPE='diffusion/models/minimax_h3/pipeline_minimax_h3.py'
FORM='entrypoints/openai/video/generation/helpers.py'
WORKER='diffusion/worker/diffusion_worker.py'
SOURCES={PIPE:N.NATIVE_PINS['pipeline_audit_only'], FORM:'d5bc5cb997b83a7295231b72977ce1e0db45e1874df154b7f4b3264091958829',
         WORKER:'ba93ac7c418325e67f4a8a73732dc7f3727a738066759f131bc64d66195f9302'}
NAN_SHA='425b31ed105dc490a2d9817a3769fa6a1c9f337bb21c63656cfc6c39eb0c4252'
WORKER_ANCHOR='        lora_backend = self.od_config.lora_backend\n'
WORKER_PATCH=WORKER_ANCHOR+'''        import os as _larry_os
        if _larry_os.environ.get("H3_LARRY_OMNI_STARTUP") == "1":
            from larry_worker_hook import activate
            activate(self)
            return
'''
FORM_ANCHOR='    input_references = input_references or []\n    input_reference_bytes: bytes | None = None\n'
FORM_PATCH='''    if _variant_os.environ.get("H3_LARRY_OMNI_STARTUP") == "1":
        _larry_extra = _parse_form_json(extra_params, expected_type=dict) or {}
        if (_variant_id or model != "minimax-h3-larry-v4-600-ema-fl2va" or num_inference_steps != 6
                or flow_shift != 12 or guidance_scale != 1 or generate_sound is not True
                or _larry_extra != {"task": "t2va", "audio_flow_shift": 3}
                or num_outputs_per_prompt != 1 or fps != 24 or num_frames != 124
                or size != "864x480" or str(seconds) != "5" or quality != "lossless"
                or input_references or input_reference is not None
                or any(x is not None for x in (control_reference, control_type, image_reference,
                    video_reference, audio_reference, source_video, source_audio, video_noise_mask,
                    audio_noise_mask, lora, negative_prompt, guidance_scale_2, true_cfg_scale,
                    boundary_ratio, width, height, short_edge, start_time_seconds, sound_duration,
                    frame_interpolation_exp, frame_interpolation_scale, frame_interpolation_model_path))
                or enable_frame_interpolation not in (None, False)):
            raise HTTPException(status_code=422, detail=("Larry standalone T2VA-only candidate: "
                "native six-step dual clocks 12/3 and generated sound; no references or runtime adapter."))
'''+FORM_ANCHOR


def file_pin(path, expected=None):
    path=Path(path)
    if path.resolve()!=path or not path.is_file():raise ValueError('canonical physical private input required: '+path.name)
    with path.open('rb') as h:digest=hashlib.file_digest(h,'sha256').hexdigest()
    if expected is not None and digest!=expected:raise ValueError('immutable source mismatch: '+path.name)
    return digest


def patched(relative, raw):
    if relative not in (WORKER,FORM) or hashlib.sha256(raw).hexdigest()!=SOURCES[relative]:
        raise ValueError('only the two reviewed private worker and form sources')
    anchor,replace=(WORKER_ANCHOR,WORKER_PATCH) if relative==WORKER else (FORM_ANCHOR,FORM_PATCH)
    s=raw.decode()
    if s.count(anchor)!=1:raise ValueError('private request anchor differs')
    s=s.replace(anchor,replace,1);compile(s,relative,'exec');return s.encode()


def prepare():
    if socket.gethostname()!='ascend58' or TARGET.exists() or TARGET.is_symlink():raise ValueError('exact authorized private target only')
    for p in (CONTROL,SOURCE):
        if not p.is_dir() or p.resolve()!=p or p.stat().st_uid!=os.getuid() or p.stat().st_mode&0o077:
            raise ValueError('private source and control paths required')
    if ARTIFACT.stat().st_size!=C.LARRY.size:raise ValueError('wrong EMA size')
    file_pin(ARTIFACT,C.LARRY.sha256)
    b=SOURCE/'omni/vllm_omni'; raw={name:(b/name).read_bytes() for name in SOURCES}
    file_pin(b/PIPE,SOURCES[PIPE]); raw={n:patched(n,raw[n]) for n in (WORKER,FORM)}
    compat=BASE/'h3-variants-322-vae-control'; nan=compat/'runtime_overlay/nan_compat_r126.py'; proof=compat/'exact-nan-322.json'
    file_pin(nan,NAN_SHA); p=json.loads(proof.read_bytes())
    if (p.get('host'),p.get('passed'),p.get('calls'),p.get('scope_restored'),p.get('source_sha256'))!=('ascend58',True,24,True,NAN_SHA):
        raise ValueError('same-host verified streamer compatibility needed')
    shutil.copytree(SOURCE,TARGET,symlinks=True,copy_function=os.link)
    for n,s in raw.items():
        where=TARGET/'omni/vllm_omni'/n
        if where.resolve()!=where:raise ValueError('do not modify redirected source')
        temp=where.with_suffix('.larry-pending')
        with temp.open('xb') as f:f.write(s)
        os.replace(temp,where)
    local=CONTROL/'larry_private_nan.py'
    with local.open('xb') as f:f.write(nan.read_bytes())
    report={'profile':'larry-v4-fl2va-t2va-6','scope':'private_larry_t2va_fp16_candidate','served':False,'source_runtime_modified':False,
            'alias':C.LARRY.alias,'projections':259,'steps':6,'tp_size':8,'sampler':N.BRIDGE_SCHEDULER,'euler_or_turbo_wired':False,
            'artifact':str(ARTIFACT),'artifact_sha':C.LARRY.sha256,'pins':SOURCES,'outputs':{k:hashlib.sha256(v).hexdigest() for k,v in raw.items()},
            'nan_compat_sha':NAN_SHA,'worker_hook_sha':file_pin(CONTROL/'larry_worker_hook.py')}
    with (TARGET/'larry-private-runtime.json').open('x') as f:json.dump(report,f,sort_keys=True,indent=2)
    return report


def validate_request(ctx):
    if (ctx.get('task'),ctx.get('num_steps'),ctx.get('video_shift'),ctx.get('audio_shift'))!=('t2va',6,12.,3.):
        raise ValueError('Larry native standalone T2VA-only request')
    if any(ctx.get(k) is not None for k in ('visual_condition','audio_condition','base_schedule','locked_audio_rows','ref_blocks',
                                           'video_edit_clean_rows','audio_edit_clean_rows','pdd_plan')):
        raise ValueError('no conditional or edited branch in this first Larry lane')
    return tuple(ctx[k] for k in ('latent_t','latent_h','latent_w','audio_t'))


def run_request(pipeline, binding, ctx):
    import torch

    t,h,w,a=validate_request(ctx)
    model=pipeline.transformer
    with torch.inference_mode():
        provisional=pipeline._build_denoise_inputs(**ctx)
        branch=provisional['branch']; del provisional  # native provisional same-seed input is never consumed
        arms, layout, _=O.arms_from_native_branch(branch,seed=ctx['seed'],padding_evidence='real native used-prefix/structural pad checked by Layout')
        larry=R.PrivateRuntime.bind(model,branch,installation=binding.installation,request=arms.request)
        larry.require_same_branch(branch)
        larry.prepare_noise(video_latent_shape=(1,24,t,h,w),audio_latent_shape=(1,32,2,a),provenance='actual local Ascend torch.Generator seed and seed+1 FP16 candidate, not CUDA parity',rng_device=pipeline.device)
        before={b.plan.module:b.hits for b in binding.installation.bindings}
        pipeline._release_stage_cache()
        v,aud,rec=larry.run()
        hit={b.plan.module:b.hits-before[b.plan.module] for b in binding.installation.bindings}
        if len(hit)!=259 or any(k<1 for k in hit.values()):raise ValueError('all 259 installed projection hooks must actually execute')
        torch.npu.synchronize(); rec.update(actual_module_hits=hit,rank=torch.distributed.get_rank(),av_verified=False)
        print('H3_LARRY_REAL_REQUEST '+json.dumps(rec,sort_keys=True),flush=True)
        pipeline._release_stage_cache()
        return pipeline._unpack_denoised_rows(branch,v,aud,latent_t=t,latent_h=h,latent_w=w,audio_t=a)


def activate(worker):
    import torch
    from vllm.distributed.parallel_state import get_tp_group
    from vllm_omni.diffusion.models.minimax_h3.denoise_loop import MiniMaxH3DenoiseBranch
    from larry_private_nan import half_nan_scope

    if (socket.gethostname(),os.environ.get(O.ENV_ENABLE),os.environ.get(O.ENV_ACK_FP16))!=('ascend58','1','1'):
        raise ValueError('not the exact explicitly enabled diagnostic')
    if (os.environ.get(O.ENV_ARTIFACT)!=str(ARTIFACT) or Path.cwd()!=RUN or worker.od_config.lora_path is not None
        or not torch.distributed.is_initialized() or torch.distributed.get_world_size()!=8
        or torch.npu.get_device_name(worker.device)!='Ascend910A'):
        raise ValueError('real private all-rank identity required')
    pipeline=worker.model_runner.pipeline; model=pipeline.transformer; group=get_tp_group()
    if pipeline.partition!='fl2va' or getattr(pipeline,'_dlo_residency_controller',None) or getattr(pipeline,'_model_cpu_offload_modules',None):
        raise ValueError('resident independent FL2VA base only')
    if getattr(worker.od_config,'step_execution',False) or worker.lora_manager is not None or hasattr(pipeline,'_larry_active'):
        raise ValueError('request-mode dedicated worker required')
    if tuple(group.ranks)!=tuple(range(8)) or group.world_size!=8 or group.rank!=torch.distributed.get_rank():
        raise ValueError('true eight rank local shard coordinators required')
    tp=B.TPContext(tuple(group.ranks),group.rank_in_group,'live explicit TP8 group; known physical HCCS islands',group)
    source=R.assert_pinned_native_sources(type(model),MiniMaxH3DenoiseBranch,require_classes=True)
    binding=O.install_at_startup(model,artifact=ARTIFACT,tp=tp,tp_receipt={'ranks':list(group.ranks),'islands':[[0,1,2,3],[4,5,6,7]],'measured_rank_local':True},
                                 acknowledge_fp16_candidate=True,source_pin=source)
    if len(binding.installation.caches)!=52:
        binding.installation.restore();raise ValueError('expected actual 51 local plus 1 model-level AdaLN cache scopes')
    old_diffuse=pipeline.diffuse; old_decode=pipeline.decode_to_mp4
    def decode(*args,**kwargs):
        with half_nan_scope() as stats:out=old_decode(*args,**kwargs)
        print('H3_LARRY_VAE_NAN '+json.dumps({'calls':stats['calls'],'rank':group.rank},sort_keys=True),flush=True)
        return out
    object.__setattr__(pipeline,'diffuse',lambda **kw:run_request(pipeline,binding,kw))
    object.__setattr__(pipeline,'decode_to_mp4',decode)
    pipeline._larry_active=binding
    def restore():
        object.__setattr__(pipeline,'diffuse',old_diffuse); object.__setattr__(pipeline,'decode_to_mp4',old_decode)
        if not binding.installation.restored:binding.installation.restore()
    atexit.register(restore)
    packet={'scope':'real resident Larry hook bind not generation','rank':group.rank,'projections':259,'tp_ranks':list(group.ranks),
            'assets':binding.receipt,'cache_scopes':len(binding.installation.caches),'av_verified':False}
    with (RUN/f'larry-ready-rank{group.rank}.json').open('x') as f:json.dump(packet,f,sort_keys=True)
    print('H3_LARRY_REAL_BIND '+json.dumps(packet,sort_keys=True),flush=True)
