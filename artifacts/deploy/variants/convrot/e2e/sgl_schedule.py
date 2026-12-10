"""Native SGLang 0.5.23 FL2VA schedule/eta0 update, for one isolated worker.

Public source: https://github.com/sgl-project/sglang/tree/297e54fd105e974cdf401e5b4d20253a22c16f90/python/sglang/multimodal_gen/runtime/pipelines_core/stages/model_specific_stages/minimax_h3
Pinned files and raw SHA256 below. time_request:32-69; timestep_preparation:
59-73,132-152,154-231; denoise_loop:102-119,420-443,529-559,569-652;
stages/denoising:827-863,895-923; task_profiles:154-155. The old installed
source receipts pin the loop, native stage and task profiles but NOT live tables.

For an independently authorized, private worker use capture_native_loop(...) at
*one* full-loop call site with that invocation's kwargs. No global hook or RPC.
The wrapper does not serialize tensors, and readbacks are never in the callback.
It returns (original result, new bounded receipt). Counting the runner calls
alone is not proof that every block executed: opt into eager hooks on exactly
50 distinct blocks to count actual full positive DiT evaluations. Graph replay,
cache, failure, or an unobservable/nonnative runner must NOT get a guessed NFE.
Instrumentation may change timings: this is a correctness run, not a timed run.

Replay: parse_receipt(r, expected_request_sha256=..., require_dense=True), then
make_step_table(...) once on the target device. update_target_ accepts FP32
*target* rows and raw positive velocity (no sign change), not packed condition
rows. For FL2VA pass all of v_video (model returns only video target rows), but
v_audio[positive.audio_target_slice]. No rollout, PDD, SDE, CFG or graph patch.
"""
from __future__ import annotations

from contextlib import ExitStack
from dataclasses import dataclass
import hashlib
import math
import re
import struct

REV = '297e54fd105e974cdf401e5b4d20253a22c16f90'
DIT = 'e889202c41dafb67b10d67b97f0d8541508036a6090af23425a5c2615d03c47a'
PINS = {
    'denoise_loop.py':'c887dfd5da1c41d088f28373971e56816cad9bb5c8f5481c1e1b9fc65aac67cb',
    'stages/denoising.py':'4dedf63d2e679c9e28f345defbad991ae284f760815b05c1f516ac72a1b98f5a',
    'time_request.py':'cf2b25a8d328b2189fd8eb75e6ead68d8d363a00f3b3d63e4f3dec857dad3912',
    'stages/timestep_preparation.py':'950825c8a318c67bc2a31d418a114f96ad9fa53d3cafc3bd2a4d75532fd4e4a7',
    'task_profiles.py':'f9ea3335aecf628271b14bab6ea8b93024a288eb7cbf3d004728df4efa314117',
}
MODES=('video','audio'); MAX_STEPS=4096

def _need(ok, msg):
    if not ok: raise ValueError(msg)

def _sha(b): return hashlib.sha256(b).hexdigest()

def _is_sha(s): return isinstance(s,str) and bool(re.fullmatch('[0-9a-f]{64}',s))

def _f32(v): return struct.unpack('<f',struct.pack('<f',v))[0]


def _encode(vals, *, sigma=True):
    _need(isinstance(vals,(list,tuple)) and 2 <= len(vals) <= MAX_STEPS+1,'bad table length')
    _need(all(type(v) in (float,int) and math.isfinite(v) and 0<=v<=1 and _f32(v)==v for v in vals),
          'requires native, exactly representable, finite FP32 table')
    if sigma:
        _need(vals[0]==1 and vals[-1]==0 and all(a>b for a,b in zip(vals,vals[1:])),
              'requires strict descending native [1,0] schedule; no replay of truncated warmup/PDD tables')
    return struct.pack('<%df'%len(vals),*vals)


def _binding(v,a):
    return _sha(b'h3.fl2va.sigmas.f32le/v1\x00'+struct.pack('<I',len(v)//4)+v+a)


def _decode(rawhex):
    _need(isinstance(rawhex,str) and 16<=len(rawhex)<=8*(MAX_STEPS+1) and len(rawhex)%8==0
          and re.fullmatch('[a-f0-9]+',rawhex),'not canonical bounded f32le hex')
    raw=bytes.fromhex(rawhex); vals=list(struct.unpack('<%df'%(len(raw)//4),raw))
    _need(_encode(vals)==raw,'noncanonical sigma'); return vals


def _document(video,audio,request_sha256,requested_steps):
    _need(_is_sha(request_sha256),'need request SHA256 (canonical request incl seed/assets/recipe), not text payload')
    _need(type(requested_steps) is int and 0<requested_steps<=MAX_STEPS,'invalid requested steps')
    v,a=_encode(video),_encode(audio); _need(len(v)==len(a),'modality length mismatch')
    return dict(schema='h3.sgl_native_schedule/v1',sglang_revision=REV,dit_sha256=DIT,
                request_sha256=request_sha256,requested_steps=requested_steps,
                video_f32le=v.hex(),audio_f32le=a.hex(),tables_sha256=_binding(v,a),
                nominal_intervals=len(video)-1)


def source_plan(torch,*,requested_steps=50,video_shift=12.,audio_shift=3.,request_sha256):
    """Reproduce the native regular CPU Torch generator; NEVER a worker capture."""
    _need(type(requested_steps) is int and 0<requested_steps<=MAX_STEPS,'bad num_steps')
    def build(s):
        _need(type(s) in (float,int) and math.isfinite(s) and s>0,'bad shift')
        base=torch.linspace(1.,0.,requested_steps+1,device='cpu',dtype=torch.float32)
        shifted=float(s)*base/(1+(float(s)-1)*base)
        shifted,_=torch.unique_consecutive(shifted,return_counts=True)
        if shifted[-1].item()>0: shifted=torch.cat([shifted,torch.tensor([0.],dtype=shifted.dtype,device='cpu')])
        return shifted.tolist()
    r=_document(build(video_shift),build(audio_shift),request_sha256,requested_steps)
    return dict(r,kind='source_prediction',effective_nfe=None,loop_calls=None,completed_steps=None,
                dense_blocks_per_step=None,shifts=[video_shift,audio_shift],torch_version=str(torch.__version__))


def _validate_sources(loop):
    from pathlib import Path
    import inspect
    p=inspect.getsourcefile(loop)
    _need(p and loop.__name__=='minimax_h3_denoise_loop','not stock full-loop entry')
    root=Path(p).resolve().parent
    _need(all(_sha((root/name).read_bytes())==pin for name,pin in PINS.items()),'installed schedule source pin mismatch')


def capture_native_loop(loop, kwargs, *, request_sha256, requested_steps, asset_sha256, audit_dense=False, dense_eager_verified=False):
    """Call the real loop ONCE. Caller owns deployment permission & request identity.

    e.g. in the private stage: result,r=capture_native_loop(minimax_h3_denoise_loop,
    loop_kwargs,request_sha256=sha,requested_steps=batch.num_inference_steps,
    audit_dense=True,asset_sha256=full_file_hash,dense_eager_verified=True).
    The last flag attests private, plain eager execution with cache/graph/compiled
    shortcuts disabled (caller-checked, NOT inferred from progress/header). Refuse non-default flow; external effective NFE hook
    counts completed real block invocations, not progress callbacks. Source pins
    checked before invocation. Does not modify global model or runtime sources.
    """
    _need(asset_sha256==DIT,'externally verified checkpoint mismatch')
    _need(type(audit_dense) is bool and type(dense_eager_verified) is bool,'bad capture mode')
    _validate_sources(loop)
    import torch
    model=kwargs['model']; branch=kwargs['positive']; runner=kwargs['model_forward']
    _need(callable(runner) and kwargs.get('rollout_ctx') is None,'native stage runner required; rollout excluded')
    _need(getattr(model.final_layer,'_pdd_heads') is None,'PDD not supported')
    _need(branch.video_target_start>0 and branch.audio_target_start==0 and kwargs.get('keyframe_cond_rows') is not None,
          'requires FL2VA keyframe anchors and target-only audio')
    r=_document(kwargs['sigmas_video'],kwargs['sigmas_audio'],request_sha256,requested_steps)
    aug=[float(kwargs[k]) for k in ('imgvid_cond_noise_aug_for_inference','audio_cond_noise_aug_for_inference')]
    _need(all(math.isfinite(x) and 0.<=x<=1. for x in aug),'invalid condition timestep')
    active=-1; counts=[]; calls=[]; ends=[]; after=kwargs.get('on_step')
    def call(m,fk,step):
        nonlocal active
        _need(m is model and type(step) is int and step==len(calls)==len(ends) and active==-1,'unexpected denoise invocation')
        calls.append(step); counts.append([]); active=step
        try: return runner(m,fk,step)
        finally: active=-1
    def finished(step,v,a):
        _need(type(step) is int and step==len(ends)==len(calls)-1 and active==-1,'unexpected completed step')
        if after is not None: after(step,v,a)
        ends.append(step)
    def observe(i):
        def done(_block,_inputs,_output):
            _need(active>=0 and len(counts[active])<51,'extra or out-of-loop block evaluation')
            counts[active].append(i)
        return done
    with ExitStack() as stack:
        if audit_dense:
            _need(len(model.blocks)==50 and len(set(map(id,model.blocks)))==50,'expected 50 distinct denoiser blocks')
            for i,b in enumerate(model.blocks): stack.callback(b.register_forward_hook(observe(i)).remove)
        result=loop(**dict(kwargs,model_forward=call,on_step=finished))
    _need(len(calls)==len(ends)==r['nominal_intervals'],'incomplete/unexpected native loop')
    full=bool(audit_dense and dense_eager_verified and all(c==list(range(50)) for c in counts))
    return result,dict(r,kind='native_loop_capture',loop_calls=len(calls),completed_steps=len(ends),
                       dense_eager_caller_attestation=dense_eager_verified,
                       effective_nfe=len(calls) if full else None,
                       dense_blocks_per_step=[len(c) for c in counts] if audit_dense else None,
                       ordered_full_blocks=full,condition_anchor_t=aug,
                       torch_version=str(torch.__version__),source_pins=dict(PINS))


def parse_receipt(r,*,expected_request_sha256,require_dense=True,allow_prediction=False):
    _need(isinstance(r,dict) and _is_sha(expected_request_sha256) and r.get('request_sha256')==expected_request_sha256,'request identity mismatch')
    _need(r.get('schema')=='h3.sgl_native_schedule/v1' and r.get('sglang_revision')==REV and r.get('dit_sha256')==DIT,'provider/model mismatch')
    v,a=(_decode(r[k+'_f32le']) for k in MODES); expected=_document(v,a,expected_request_sha256,r['requested_steps'])
    _need(all(r[k]==x for k,x in expected.items()),'table hash or length mismatch')
    n=len(v)-1
    if r['kind']=='source_prediction':
        _need(allow_prediction and not require_dense and r.get('effective_nfe') is None and r.get('loop_calls') is None,'not an observed result')
    else:
        _need(r['kind']=='native_loop_capture' and r['source_pins']==PINS and type(r['loop_calls']) is int
              and type(r['completed_steps']) is int and r['loop_calls']==r['completed_steps']==n,'invalid capture')
        anchors=r['condition_anchor_t']; _need(isinstance(anchors,list) and len(anchors)==2 and all(type(x) is float and math.isfinite(x) and 0<=x<=1 for x in anchors),'bad anchor metadata')
        if require_dense or r['effective_nfe'] is not None:
            _need(type(r['effective_nfe']) is int and r['effective_nfe']==n and r['ordered_full_blocks'] is True and r.get('dense_eager_caller_attestation') is True and r['dense_blocks_per_step']==[50]*n,'no observable dense evaluation count')
    return {'video':v,'audio':a}


@dataclass(frozen=True)
class StepTable:
    t: object   # FP32 per-target DiT timestep; anchors handled separately
    sigma_t: object
    ratio: object
    one_minus_ratio: object


def make_step_table(torch,sigmas,*,device):
    _encode(sigmas)
    # Complement once in Python float then narrow. The native driver complements
    # the result again IN FP32 before calculating denoised; don't use current sigma directly.
    t=torch.tensor([1.-float(s) for s in sigmas[:-1]],device=device,dtype=torch.float32)
    s=torch.tensor(sigmas,device=device,dtype=torch.float32); r=s[1:]/s[:-1]
    return StepTable(t,1.-t,r,1.-r)


def update_target_(torch,target,positive_velocity,table,step):
    """FP32 target view updated in place. Preserve velocity; no host tensor reads."""
    _need(type(step) is int and 0<=step<table.ratio.numel(),'invalid step')
    _need(target.dtype==torch.float32 and target.device==positive_velocity.device==table.t.device and target.shape==positive_velocity.shape and positive_velocity.is_floating_point(),'wrong target/velocity layout')
    with torch.inference_mode():
        scratch=torch.mul(table.sigma_t[step],positive_velocity.float())
        torch.add(target,scratch,out=scratch)
        # Keep 5 separate operations, no addcmul/lerp/FMA/reassociation.
        torch.mul(table.one_minus_ratio[step],scratch,out=scratch)
        torch.mul(table.ratio[step],target,out=target)
        torch.add(target,scratch,out=target)
    return target
