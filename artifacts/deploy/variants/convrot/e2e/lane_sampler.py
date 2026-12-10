"""Audited single-card FL2VA sampler; no CLI, parameter installs or auto-launch.

C51 caller owns the admitted engine, head weights, actual embedding/condition
provenance, fresh private lease guard and enclosing OS kill timeout. Only this
800x448x107/24, 2 clean keyframes, positive 50-step native path is supported.
No hidden-state caching. Static weights, presentation and precomputed positions
may of course be reused. Returns target latent *rows*, never an encoded AV clip.

RNG provenance: SGLang 297e54fd105e974cdf401e5b4d20253a22c16f90,
https://github.com/sgl-project/sglang/tree/297e54fd105e974cdf401e5b4d20253a22c16f90/python/sglang/multimodal_gen/runtime/pipelines_core/stages/model_specific_stages/minimax_h3
stages/latent_preparation.py:87-144, condition_noise.py:24-118,
packed_tokens.py:24-41, stages/denoising.py:1226-1273, denoise_loop.py:519-559,
596-651. Upstream keyframe_encoding.py separately forks RNG and seeds 42 for
*each* VAE posterior sample; input clean rows must already include the native
normalization/patchification. Never use request-seeded re-encoding as a shortcut.
Identical CPU seeds do NOT alone prove identical releases/backends or
4090 row bytes: cross-device initialization SHA comparison is a separate gate.
"""
from __future__ import annotations
from dataclasses import dataclass
import hashlib
import math
import time

if __package__:
    from . import sgl_schedule as schedule_lib
else:
    import sgl_schedule as schedule_lib

PINS = {
    'stages/latent_preparation.py':'9c0ebe40f929871da96a5c40836ae97f15500a7f35c41cb6611443fdda06bfc4',
    'condition_noise.py':'e1ad6374545fde1a1fa819f9558a4d4f8b0816f3303e54b8d6b3dfcc28bd23ee',
    'packed_tokens.py':'5441c9c3eb183a7694902f093c0ec5c9ffcf4351b4f8c64011cc75a85aff29da',
    'stages/denoising.py':schedule_lib.PINS['stages/denoising.py'],
}
# Audited C51 one-step ~134s for stack only (no scheduler or init). This floor
# is conservative admission, NOT a promised bound or timing. Caller may raise it.
MIN_STEP_RESERVE_S=150.
SCOPE={'diagnostic_first_two_intervals':2,'diagnostic_full':50,'matched_full':50}


def need(ok,reason):
    if not ok: raise ValueError(reason)


def _sha(x):
    """Explicit untimed numerical audit; only hash escapes, no saved tensor."""
    return hashlib.sha256(x.detach().to('cpu').contiguous().numpy().tobytes()).hexdigest()


def _patch(x):
    b,c,t,h,w=x.shape
    need(b==1 and c==24 and h%2==0 and w%2==0,'unexpected video latent dimensions')
    return x.reshape(1,c,t,h//2,2,w//2,2).permute(0,2,3,5,1,4,6).reshape(-1,96).contiguous()


def native_noise(torch, clean_cond, *, seed, imgvid_cond_noise_aug, device):
    """Return (FP32 video target rows, audio target rows, fixed anchor rows, hashes).

    clean_cond is [700,96] from the two pinned clean FP32 keyframe encodings
    *in first, last order*. Stock mixes where clean rows live; require CPU
    staging to mirror C49's actual clean outputs, before the one H2D copy.
    """
    need(seed is None or (type(seed) is int and 0<=seed<1<<63),'need canonical nonnegative request seed')
    seed=42 if seed is None else seed
    need(type(imgvid_cond_noise_aug) in (float,int) and 0<=imgvid_cond_noise_aug<=1,'bad imgvid condition augmentation')
    need(clean_cond.device.type=='cpu' and clean_cond.dtype==torch.float32 and tuple(clean_cond.shape)==(700,96) and clean_cond.is_contiguous() and bool(clean_cond.isfinite().all()),'need complete FP32 CPU clean first/last rows')
    def draw(shape):
        return torch.randn(shape,generator=torch.Generator(device='cpu').manual_seed(seed),device='cpu',dtype=torch.float32)
    video=_patch(draw((1,24,32,28,50))); audio=draw((356,32)); aug=float(imgvid_cond_noise_aug)
    if aug==1.: cond=clean_cond.clone()
    else:
        a=torch.tensor(aug,dtype=torch.float32,device='cpu'); parts=[]
        for clean in clean_cond.split(350,dim=0):
            noise=_patch(draw((1,24,34,28,50))[:,:,:1]); parts.append(a*clean+(1.-a)*noise)
        cond=torch.cat(parts,dim=0).contiguous()
    proof=dict(seed=seed,imgvid_cond_noise_aug=aug,torch_cpu_rng_version=str(torch.__version__),
               raw_video_shape=[1,24,32,28,50],audio_draw_shape=[356,32],
               raw_anchor_draw_shape=None if aug==1. else [1,24,34,28,50],
               independent_generators=2 if aug==1. else 4,release_sources=dict(PINS),
               video_sha256=_sha(video),audio_sha256=_sha(audio),clean_cond_sha256=_sha(clean_cond),anchor_sha256=_sha(cond))
    return video.to(device),audio.to(device),cond.to(device),proof


@dataclass(frozen=True)
class Budget:
    # Absolute time.monotonic() deadline; authorize additionally validates
    # target BOOTTIME, identity & live lease; hard kill owned by outside launcher.
    deadline:float
    per_step_s:float
    cleanup_s:float=30.

    def check(self,remaining,authorize):
        need(callable(authorize) and authorize() is True,'authorization expired')
        need(type(remaining) is int and 0<=remaining<=50 and all(type(v) in (int,float) and math.isfinite(v) for v in (self.deadline,self.per_step_s,self.cleanup_s)) and self.per_step_s>=MIN_STEP_RESERVE_S and self.cleanup_s>=10.,'bad sampler budget')
        need(time.monotonic()+self.cleanup_s+self.per_step_s*remaining<self.deadline,'insufficient complete-run time budget')


def _plan(r,request_sha256,mode,aug):
    need(mode in SCOPE,'unknown run mode')
    diag=mode.startswith('diagnostic_'); predicted=r.get('kind')=='source_prediction'
    s=schedule_lib.parse_receipt(r,expected_request_sha256=request_sha256,require_dense=not (diag and predicted),allow_prediction=diag)
    need(r['requested_steps']==r['nominal_intervals']==50,'no shortened or rescaled schedule')
    if predicted: need(diag and r.get('shifts')==[12.,3.],'prediction is diagnostic stock FL2VA only')
    else: need(r['condition_anchor_t']==[float(aug),1.],'reference anchor-time mismatch')
    return s


def _audit_step(torch,c51,r,v,a,layout):
    b=r['backbone']; ls=b['layers']; tile=(layout.n+1023)//1024
    need(r['phase']=='returned_raw_positive_logits' and len(ls)==b['depth']==b['global_attention_calls']==50 and b['m']==layout.n and b['valid_keys']==layout.n-layout.pad and b['ntiles']==tile and b['projection_tile_calls']==dict.fromkeys(c51.lb.OPS,tile*50),'incomplete returned backbone or heads')
    prev=None
    for i,row in enumerate(ls):
        before,after=row['previous_live_sha256'],row['live_output_sha256']
        need(row['index']==i and row['audited'] is True and schedule_lib._is_sha(before) and schedule_lib._is_sha(after) and before!=after and (i==0 or before==prev),'missing ordered 50-block audit chain');prev=after
    need(r['final_live_words_sha256']==prev,'final hidden receipt mismatch')
    for key,x,m,k in [('video',v,layout.video,96),('audio',a,layout.audio,32)]:
        d=r[key+'_logits'];need(x.dtype==torch.float32 and x.is_contiguous() and tuple(x.shape)==(m,k) and d['shape']==[m,k] and d['dtype']=='FP32' and d['finite'] is True and schedule_lib._is_sha(d['sha256']) and d['sha256']==_sha(x),'returned logits mismatch')
    return ls[0]['previous_live_sha256'],prev


def run_sampler(torch,engine,io,packed,position,refined_text,clean_cond,*,schedule,request_sha256,seed,
                imgvid_cond_noise_aug,mode,budget,authorize,report,expected_inputs=None):
    """Drive C51.full_step with the entire provided sigma grid (never regenerate).

    External matched receipt provenance is required for `matched_full`; SHA
    strings are checks, not signatures. expected_inputs must bind pre-noise,
    prepared anchors, both initial targets and post-refiner text using hashes of
    the actual independent reference rows (not this run's own values). No mode
    confers media/quality/speed acceptance. Diagnostic prefix returns PARTIAL
    target rows labelled nonterminal, not decodable as a completed sample.
    On failure report preserves the count of previously audited evaluations; it
    never returns a partial tensor as a full sample or retries an evaluation.
    """
    if __package__: from . import c51_long as c51
    else: import c51_long as c51
    need(report=={} and isinstance(report,dict),'fresh receipt required')
    report.update(scope='C51 scored dense evaluations, not AV clip or CUDA comparison',mode=mode,nfe=0,updates=0,attempted_steps=0,
                  terminal_denoise=False,completed=False,full_clip=False,parity_4090=False,steps=[],phase='admission')
    tables=_plan(schedule,request_sha256,mode,imgvid_cond_noise_aug); count=SCOPE[mode]
    budget.check(count,authorize)
    dev=torch.device('npu:0'); need(torch.is_inference_mode_enabled() and torch.npu.device_count()==1 and torch.npu.get_device_name(0)=='Ascend910A' and torch.npu.current_device()==0,'single-card inference required')
    # Only the admitted C51 engine and pinned real heads can produce this path.
    need(type(engine) is c51.lb._Engine and type(io) is c51.dit.DiTIO and engine.stack_ok and not engine.closed and not engine.failed,'unadmitted C51 stack/heads')
    p=packed.receipt(); c51.check_plan(p); need(position.device==dev and position.dtype==torch.float32 and _sha(position)==p['fp32_position_sha256'],'position mismatch')
    need(refined_text.device==dev and refined_text.dtype==torch.float32 and tuple(refined_text.shape)==(packed.layout.text,5376) and refined_text.is_contiguous() and bool(refined_text.isfinite().all()),'need supplied finite post-refiner rows')
    video,audio,anchor,noise=native_noise(torch,clean_cond,seed=seed,imgvid_cond_noise_aug=imgvid_cond_noise_aug,device=dev)
    supplied={k:noise[k] for k in ('video_sha256','audio_sha256','clean_cond_sha256','anchor_sha256')};supplied['refined_text_sha256']=_sha(refined_text)
    if mode=='matched_full' or expected_inputs is not None:
        need(isinstance(expected_inputs,dict) and supplied==expected_inputs,'independent reference input/seed words mismatch')
    need(_sha(anchor)==noise['anchor_sha256'],'anchor H2D mismatch')
    for x,key in [(video,'video_sha256'),(audio,'audio_sha256')]: need(_sha(x)==noise[key],'target H2D mismatch')
    report.update(request_sha256=request_sha256,tables_sha256=schedule['tables_sha256'],schedule_kind=schedule['kind'],
                  requested_steps=schedule['requested_steps'],schedule_intervals=schedule['nominal_intervals'],reference_nfe=schedule['effective_nfe'],
                  planned_evaluations=count,noise=noise,inputs=supplied,matching_reference_claim=False,phase='sampling')
    tv,ta=(schedule_lib.make_step_table(torch,tables[k],device=dev) for k in ('video','audio'))
    first_inputs=set(); highest=0.
    for i in range(count):
        budget.check(count-i,authorize)
        need(time.monotonic()+budget.cleanup_s+max(highest,budget.per_step_s)*(count-i)<budget.deadline,'observed iteration duration exceeds remaining budget')
        # Absolute calendar lease is rechecked at every block by the engine itself.
        step_r={}; begin=time.monotonic(); report['attempted_steps']+=1
        clocks=[1.-tables[k][i] for k in ('video','audio')]
        v,a=c51.full_step(torch,engine,io,packed,position,refined_text,anchor,audio,video,*clocks,imgvid_cond_noise_aug,step_r,verify=True)
        need(v.device==a.device==dev,'logits left NPU'); first,last=_audit_step(torch,c51,step_r,v,a,packed.layout)
        expected_clocks=tuple(map(schedule_lib._f32,(*clocks,max(clocks[0],imgvid_cond_noise_aug))))
        need(tuple(step_r['head_role_times'])==expected_clocks and tuple(step_r['model_clock_rows'])==tuple(sorted(set(expected_clocks))),'model stepped wrong clocks')
        need(first not in first_inputs,'stale/reused embedded inputs'); first_inputs.add(first); report['nfe']+=1
        schedule_lib.update_target_(torch,video,v,tv,i);schedule_lib.update_target_(torch,audio,a,ta,i);torch.npu.synchronize()
        need(bool(video.isfinite().all()) and bool(audio.isfinite().all()),'non-finite updated state'); budget.check(0,authorize)
        need(_sha(anchor)==noise['anchor_sha256'],'condition rows changed'); dt=time.monotonic()-begin;highest=max(highest,dt)
        report['steps'].append(dict(index=i,head_role_times=list(expected_clocks),input_hidden_sha256=first,output_hidden_sha256=last,
                                   video_logits_sha256=step_r['video_logits']['sha256'],audio_logits_sha256=step_r['audio_logits']['sha256'],
                                   video_target_sha256=_sha(video),audio_target_sha256=_sha(audio),block_calls=50,fa_calls=50,wall_s_with_audits=dt))
        report['updates']+=1
    need(report['attempted_steps']==report['updates']==report['nfe']==count,'incomplete step accounting')
    terminal=count==len(tables['video'])-1 and tables['video'][count]==tables['audio'][count]==0.
    need(terminal==(mode!='diagnostic_first_two_intervals'),'unsupported terminal state')
    report.update(phase='complete_latents' if terminal else 'nonterminal_diagnostic_prefix',completed=True,terminal_denoise=terminal,
                  next_sigma_video=tables['video'][count],next_sigma_audio=tables['audio'][count],
                  final_video_rows_sha256=_sha(video),final_audio_rows_sha256=_sha(audio))
    return video,audio
