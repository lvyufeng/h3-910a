#!/usr/bin/env python3
"""Pika original T2VA-on-FL2VA request hook for a pinned private Omni worker.

No code is patched by importing this module. An explicitly isolated loader may
install the hook on the already allocated pipeline and manager instance. The
request-mode runner uses the original Pika re-noise arithmetic; no native Euler,
Turbo classifier, Ref2VA, reference image or production integration is implied.
"""
from __future__ import annotations

import hashlib
import inspect
import json
import os
from pathlib import Path
import socket

import pika_native_denoise as D
import pika_peft_dynamic as P
import pika_private_runtime as R
import pika_real_manager_canary as C
from pika_tensor_runtime import make_initial_noise

ALIAS='pika-h3-flex-fl2va-6'
ARTIFACT=Path('/home/h3-variants-436-peer/pika-fl2va-adapter.safetensors')
SNAPSHOT='/home/h3-variants-437-copied-runtime'
MANAGER_PIN='14d41a6e58edd7fbafdcbf835b19e9b90acb087fc533ec506ab8b3fe43192328'
NAN_PIN='425b31ed105dc490a2d9817a3769fa6a1c9f337bb21c63656cfc6c39eb0c4252'
SCOPE='private_pika_t2va_fp16_candidate_fp32_latents_not_ref2va'


def require_geometry(context):
    if context.get('task')!='t2va' or context.get('num_steps')!=6 or context.get('video_shift')!=12 or context.get('audio_shift')!=3:
        raise R.PrivateRuntimeError('independent Pika T2VA request only: 6/12/3; no conditioned task or substitute sampler')
    if any(context.get(x) is not None for x in ('visual_condition','audio_condition','pdd_plan','base_schedule','locked_audio_rows','ref_blocks',
                                                'video_edit_clean_rows','audio_edit_clean_rows','continuation')):
        raise R.PrivateRuntimeError('reference/edit/PDD/native ladder unsupported in this exact T2VA first lane')
    try: t,h,w,a=[context[k] for k in ('latent_t','latent_h','latent_w','audio_t')]
    except KeyError as exc:raise R.PrivateRuntimeError('explicit native geometry is required') from exc
    if any(type(n) is not int or n<=0 for n in (t,h,w,a)) or h%2 or w%2:
        raise R.PrivateRuntimeError('invalid native Pika noise geometry')
    if type(context.get('seed')) is not int or context['seed']<0:raise R.PrivateRuntimeError('nonnegative actual request seed required')
    return t,h,w,a


def native_singleton_converter(plan, *, base=None):
    """Convert all released B×N×D noise draws into the actual native N×D ABI."""
    raw=D.native_noise_converter() if base is None else base
    t,h,w=plan.latent_grid
    expected={'video':(1,t*(h//2)*(w//2),96),'audio':(1,2*plan.audio_noise_shape[1],32)}
    def convert(modality, tensor):
        if modality not in expected:raise R.PrivateRuntimeError('unknown original noise role')
        packed=raw(modality,tensor)
        if tuple(packed.shape)!=expected[modality]:
            raise R.PrivateRuntimeError(f'{modality}: released packed shape {tuple(packed.shape)} must equal {expected[modality]}')
        return packed[0]
    return convert


def runtime_request(pipeline, manager, logical, context, *, torch, publish=None):
    t,h,w,a=require_geometry(context); seed=context['seed']; D.require_guard()
    physical=R.physical_wrapper_names(logical)
    R.require_routing(R.audit_live_manager(manager,physical))
    if (getattr(manager,'_active_adapter_id',None)!=C.LORA_ID or getattr(manager,'_registered_adapters',{}).get(C.LORA_ID) is not pipeline._pika_model):
        raise R.PrivateRuntimeError('request requires this exact pinned active manager adapter')
    if pipeline.partition!='fl2va' or pipeline._fasth3 or pipeline._fasth3_checkpoint:
        raise R.PrivateRuntimeError('actual pipeline must be dedicated FL2VA base with no distilled checkpoint')
    options=getattr(pipeline,'od_config',None)
    if getattr(options,'step_execution',False) or getattr(pipeline,'_model_cpu_offload_modules',None) or getattr(pipeline,'_dlo_residency_controller',None):
        raise R.PrivateRuntimeError('request mode/resident model required')
    checked_context=dict(context)
    # Use native branch assembly only. Its provisional native noise is overridden
    # by a pinned external-shape initial draw below; it is never used by the sampler.
    inputs=pipeline._build_denoise_inputs(**checked_context)
    branch=inputs['branch']
    if any(inputs.get(x) is not None for x in ('pdd_plan','cond_anchor','audio_anchor','video_edit','audio_edit')):
        raise R.PrivateRuntimeError('unexpected native condition/edits or PDD')
    if not bool(branch.update_mask.all()) or not bool(branch.audio_update_mask.all()):
        raise R.PrivateRuntimeError('this first T2VA variant may not contain anchors or locked audio')
    plan=D.build_plan(variant='fl2va', request_seed=seed,latent_grid=(t,h,w),
                      video_noise_shape=(1,t,24,h,w),audio_noise_shape=(1,a,64))
    backend=D.native_torch_backend(torch_module=torch,device=str(pipeline.device))
    converter=native_singleton_converter(plan)
    vi,au=make_initial_noise(backend,video_shape=plan.video_noise_shape,audio_shape=plan.audio_noise_shape,seed=seed)
    v,aud=converter('video',vi),converter('audio',au)
    if v.dtype!=torch.float32 or aud.dtype!=torch.float32:raise R.PrivateRuntimeError('original FP32 latent state expected')
    pipeline._release_stage_cache()
    result=R.run_six_forward(sampler=D.native_pika_denoise, model=pipeline.transformer,positive=branch,
                           backend=backend,plan=plan,initial_target_video_rows=v,initial_target_audio_rows=aud,
                           request_seed=seed,noise_to_rows=converter,lora_binding='all_312_live_logical_208_physical',publish=publish)['result']
    report=result.summary(); report.update(scope=SCOPE,device_rng=str(pipeline.device),native_rng_used_for_pika=False,full_vae_or_av_verified=False)
    torch.npu.synchronize()
    print('H3_PIKA_REAL_REQUEST '+json.dumps(report,sort_keys=True),flush=True)
    pipeline._release_stage_cache()
    return pipeline._unpack_denoised_rows(branch,result.video_rows,result.audio_rows,latent_t=t,latent_h=h,latent_w=w,audio_t=a)


def bind_adapter(pipeline, *, lora_request, lora_path, dtype):
    """Loader hook for exactly one distinct adapter in the actual manager ABI."""
    import torch
    from importlib import import_module

    p=Path(lora_path)
    if p!=ARTIFACT or p.resolve()!=p or dtype!=torch.float16 or int(lora_request.lora_int_id)!=C.LORA_ID:
        raise R.PrivateRuntimeError('wrong original FL2VA Pika artifact/FP16 candidate/id')
    C.require_exact_artifact(p,P.FL2VA_ADAPTER_SHA256)
    header=C.load_real_header(p); spec=P.spec_from_real_header(header); lora=import_module('vllm_omni.diffusion.models.minimax_h3.lora')
    model=C._build_peft_lora_model({'torch':torch,'safetensors':import_module('safetensors'),
                    'vllm_omni.diffusion.models.minimax_h3.lora':lora},p,spec)
    C._pack_fc1(lora,model); C._audit_lora_model(model,spec)
    R.physical_wrapper_names(model.loras)
    pipeline._pika_model=model
    return model,C._peft_helper(lora,spec)


def require_peft_backend(backend):
    """The pinned CLI serializes this string-valued enum across workers."""
    if getattr(backend,'value',backend)!='peft':
        raise R.PrivateRuntimeError('only the exact PEFT manager backend is admitted')


def activate_worker(worker, cls, backend):
    """Called only by the new private DiffusionWorker after its real model load."""
    import torch
    from vllm_omni.lora.request import LoRARequest

    require_peft_backend(backend)
    if os.environ.get('H3_PIKA_PRIVATE_PROFILE')!=ALIAS or socket.gethostname()!='ascend58':
        raise R.PrivateRuntimeError('isolated Pika PEFT worker only')
    pipe=worker.model_runner.pipeline
    if pipe is None or pipe.partition!='fl2va' or worker.od_config.lora_path is not None:
        raise R.PrivateRuntimeError('use the explicit independent runtime with no static CLI lora')
    if not torch.distributed.is_initialized() or torch.distributed.get_world_size()!=8 or torch.npu.get_device_name(worker.device)!='Ascend910A':
        raise R.PrivateRuntimeError('must bind real 910A TP8 isolated worker')
    source_manager=Path(inspect.getsourcefile(cls)).resolve()
    if R.sha256_file(source_manager)!=MANAGER_PIN:raise R.PrivateRuntimeError('physical LoRA manager source differs from audited pin')
    manager=cls(pipeline=pipe,device=worker.device,dtype=worker.od_config.dtype,max_cached_adapters=1,lora_path=None,lora_scale=1.0)
    restore=attach(pipe,manager,source=Path(inspect.getsourcefile(type(pipe))).resolve())
    static_request=LoRARequest(lora_name=ALIAS,lora_int_id=C.LORA_ID,lora_path=str(ARTIFACT))
    try:
        manager.set_active_adapter(static_request,1.0)
        result=R.require_routing(R.audit_live_manager(manager,R.physical_wrapper_names(pipe._pika_model.loras)))
        # Server requests carry no explicit loader selector. A dedicated manager
        # instance keeps this one adapter resident, while any alternate request-
        # level adapter or scale is refused (not ignored or silently substituted).
        activate=manager.set_active_adapter
        def require_fixed(lora_request,lora_scale=1.0):
            if lora_request is not None or float(lora_scale)!=1.0:
                raise R.PrivateRuntimeError('dedicated Pika does not accept request LoRA/scale changes')
            activate(static_request,1.0)
        manager.set_active_adapter=require_fixed
        worker.lora_manager=manager
    except BaseException:
        restore()
        raise
    print('H3_PIKA_REAL_BIND '+json.dumps({'rank':torch.distributed.get_rank(),'logical':312,'physical':208,'routing':result,
                                         'alias':ALIAS,'precision':'fp16-candidate','scope':SCOPE},sort_keys=True),flush=True)


WORKER_PIN='ba93ac7c418325e67f4a8a73732dc7f3727a738066759f131bc64d66195f9302'
WORKER_ANCHOR='        lora_backend = self.od_config.lora_backend\n'
WORKER_INSERT=WORKER_ANCHOR+'''        import os as _pika_os
        if _pika_os.environ.get("H3_PIKA_PRIVATE_PROFILE"):
            from pika_request_hook import activate_worker
            activate_worker(self, DiffusionLoRAManager, lora_backend)
            return
'''


def patch_worker(data):
    if hashlib.sha256(data).hexdigest()!=WORKER_PIN:raise R.PrivateRuntimeError('worker source is not the exact audited revision')
    src=data.decode()
    if src.count(WORKER_ANCHOR)!=1:raise R.PrivateRuntimeError('unexpected actual worker manager init anchor')
    out=src.replace(WORKER_ANCHOR,WORKER_INSERT,1); compile(out,'diffusion_worker.py','exec');return out.encode()


WORKER_PATH='diffusion/worker/diffusion_worker.py'
PIPE_PATH='diffusion/models/minimax_h3/pipeline_minimax_h3.py'
ROUTE_PATH='entrypoints/openai/video/generation/helpers.py'
ROUTE_PIN='d5bc5cb997b83a7295231b72977ce1e0db45e1874df154b7f4b3264091958829'
ROUTE_ANCHOR='    input_references = input_references or []\n    input_reference_bytes: bytes | None = None\n'
ROUTE_INSERT='''    if _variant_os.environ.get("H3_PIKA_PRIVATE_PROFILE"):
        _pika_extra = _parse_form_json(extra_params, expected_type=dict) or {}
        if (_variant_os.environ.get("H3_PIKA_PRIVATE_PROFILE") != "pika-h3-flex-fl2va-6"
                or _variant_id or model != "pika-h3-flex-fl2va-6" or num_inference_steps != 6
                or flow_shift != 12 or guidance_scale != 1 or generate_sound is not True
                or _pika_extra != {"task": "t2va", "audio_flow_shift": 3}
                or num_outputs_per_prompt != 1 or fps != 24 or num_frames != 124
                or size != "864x480" or str(seconds) != "5" or quality != "lossless"
                or input_references or input_reference is not None
                or any(x is not None for x in (control_reference, control_type, image_reference,
                    video_reference, audio_reference, source_video, source_audio, video_noise_mask,
                    audio_noise_mask, lora, negative_prompt, guidance_scale_2, true_cfg_scale,
                    boundary_ratio, width, height, short_edge, start_time_seconds, sound_duration,
                    frame_interpolation_exp, frame_interpolation_scale, frame_interpolation_model_path))
                or enable_frame_interpolation not in (None, False)):
            raise HTTPException(status_code=422, detail=("Independent Pika T2VA-only candidate: "
                "864x480/124f, 6/12/3, generated sound, fixed resident adapter, no references or extras."))
'''


def patch_route(data):
    if hashlib.sha256(data).hexdigest()!=ROUTE_PIN:raise R.PrivateRuntimeError('form source is not the exact audited revision')
    src=data.decode()
    if src.count(ROUTE_ANCHOR)!=1:raise R.PrivateRuntimeError('unexpected Pika form request anchor')
    out=src.replace(ROUTE_ANCHOR,ROUTE_INSERT+ROUTE_ANCHOR,1); compile(out,ROUTE_PATH,'exec');return out.encode()


def prepare_private(target, *, source=Path(SNAPSHOT)):
    """Create the independent private runtime; it does not start a service."""
    import shutil

    target=Path(target)
    if socket.gethostname()!='ascend58' or source!=Path(SNAPSHOT) or target!=Path('/home/h3-variants-324-pika-runtime'):
        raise R.PrivateRuntimeError('exact approved host and independent runtime root only')
    if source.resolve()!=source or source.stat().st_mode&0o077 or source.stat().st_uid!=os.getuid() or target.exists() or target.is_symlink():
        raise R.PrivateRuntimeError('use a fresh private root, never edit a shared runtime')
    pkg=Path(__file__).resolve().parent
    guard=Path('/home/h3-variants-322-vae-control'); shim=guard/'runtime_overlay/nan_compat_r126.py'
    proof=json.loads((guard/'exact-nan-322.json').read_bytes())
    if R.sha256_file(shim)!=NAN_PIN or (proof.get('host'),proof.get('passed'),proof.get('calls'),proof.get('scope_restored'),proof.get('source_sha256'))!=('ascend58',True,24,True,NAN_PIN):
        raise R.PrivateRuntimeError('exact same-host streamer compatibility proof required')
    C.require_exact_artifact(ARTIFACT,P.FL2VA_ADAPTER_SHA256)
    before=source/'omni/vllm_omni'; R.verify_pinned_pipeline(before/PIPE_PATH)
    changes={WORKER_PATH:patch_worker((before/WORKER_PATH).read_bytes()),ROUTE_PATH:patch_route((before/ROUTE_PATH).read_bytes())}
    s={'profile':ALIAS,'scope':SCOPE,'exact_weights_sha256':P.FL2VA_ADAPTER_SHA256,
       'pipeline_sha256':R.PINNED_PIPELINE_SHA256,'nan_shim_sha256':NAN_PIN,'nan_proof_sha256':R.sha256_file(guard/'exact-nan-322.json'),
       'modified_runtime_sources':{n:hashlib.sha256(v).hexdigest() for n,v in changes.items()},
       'source_runtime_modified':False,'served':False}
    local_nan=pkg/'pika_private_nan.py'
    if local_nan.exists() or local_nan.is_symlink():raise R.PrivateRuntimeError('choose a fresh private copied source bundle')
    with local_nan.open('xb') as f:f.write(shim.read_bytes())
    shutil.copytree(source,target,symlinks=True,copy_function=os.link)
    for n,value in changes.items():
        dst=target/'omni/vllm_omni'/n
        if dst.resolve()!=dst:raise R.PrivateRuntimeError('refuse redirected private destination')
        pending=dst.with_suffix('.pika-pending')
        with pending.open('xb') as f:f.write(value)
        os.replace(pending,dst)
    with (target/'pika-private-runtime.json').open('x') as f:json.dump(s,f,indent=2,sort_keys=True)
    return s


def scoped_stream_decode(pipeline):
    """Guard exactly this pipeline instance's native decoder, not checkpoint files."""
    from pika_private_nan import half_nan_scope

    original=pipeline.decode_to_mp4
    def decode(*args,**kwargs):
        with half_nan_scope() as stats:
            result=original(*args,**kwargs)
        print('H3_PIKA_VAE_NAN '+json.dumps({'calls':stats['calls'],'model':ALIAS},sort_keys=True),flush=True)
        return result
    return decode


def attach(pipeline, manager, *, source):
    """Use exact native object identities; caller owns lifecycle/served alias.

    No HTTP or worker registration is attempted here. The actual worker must
    call this before enabling any request, and must guarantee independent PID,
    static adapter ID/path, model ABI and same-generation hardware.
    """
    if socket.gethostname()!='ascend58' or not type(pipeline).__module__.startswith('vllm_omni.') or manager.pipeline is not pipeline:
        raise R.PrivateRuntimeError('only exact separately leased native pipeline/manager pair')
    source=Path(source)
    if source!=Path(inspect.getsourcefile(type(pipeline))).resolve():raise R.PrivateRuntimeError('wrong bound pipeline source')
    R.verify_pinned_pipeline(source)
    if hasattr(pipeline,'_pika_model'):raise R.PrivateRuntimeError('separate new private pipeline instance required')
    old_loader,old_validate,old_diffuse,old_decode=[getattr(pipeline,x) for x in ('_load_diffusion_lora_adapter','_validate_diffusion_lora_binding','diffuse','decode_to_mp4')]
    before=R.classifier_snapshot(pipeline)
    def loader(**kw):
        model,helper=bind_adapter(pipeline,**kw)
        R.assert_classifiers_untouched(pipeline,before,adapter_id=model.id)
        return model,helper
    def validate(**kw):
        model=kw['lora_model']; logical=kw['bound_lora_names']
        if model is not pipeline._pika_model or len(logical)!=312 or set(model.loras)!=set(logical):
            raise R.PrivateRuntimeError('complete all-312 Pika manager bind required; no baseline fallback')
    def request(**kw):
        import torch

        if not hasattr(pipeline,'_pika_model'):raise R.PrivateRuntimeError('Pika was not activated')
        R.assert_classifiers_untouched(pipeline,before,adapter_id=pipeline._pika_model.id)
        return runtime_request(pipeline,manager,pipeline._pika_model.loras,kw,torch=torch)
    slots=('_load_diffusion_lora_adapter','_validate_diffusion_lora_binding','diffuse','decode_to_mp4')
    for n,fn in zip(slots,(loader,validate,request,scoped_stream_decode(pipeline))):object.__setattr__(pipeline,n,fn)
    def restore():
        for n,fn in zip(slots,(old_loader,old_validate,old_diffuse,old_decode)):object.__setattr__(pipeline,n,fn)
        if hasattr(pipeline,'_pika_model'):object.__delattr__(pipeline,'_pika_model')
    return restore
