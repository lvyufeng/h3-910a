"""C119: fresh separately registered prefix only; this file grants no authority.

The private one-shot controller reads a *positive* C112 receipt and its original
execution gate, then calls their exact producer/DiT bodies and the native updater
in-process. C112 measured 1135.860 s (~751 s to the first front, ~385 s
thereafter). A second walk at that observed duration would leave ~579 s of
2100 s for both native transitions, variation and cleanup: a budget, not a
measurement of step 1. Require 1850 s before producers; 1000/500 s before
walks 0/1, and 2240 s lease remaining at handoff. No partial enrollment,
saved latents, NFE extrapolation, replay of C51, or production sampler claim.
No fake conditional velocity padding: read the two original final linear
returns already computed by C112; the raw returned target planes must match.
"""
from __future__ import annotations
import ast
from contextlib import contextmanager
from itertools import groupby
from pathlib import Path
from types import SimpleNamespace as NS
import gc,hashlib,importlib,math,struct,time
if __package__:
    from . import c112_local_first_forward as c112
else:
    import c112_local_first_forward as c112
n=c112.native;need=n.need
RUN='e2e20261210c119';ROOT=Path('/home/h3-convrot-i8-'+RUN)
C112='d23eace0871f70470cc9dafa2a6595df074b072ae04d0529bcf1ffccac0bc8cf'
HIST_ROOT=Path('/home/h3-convrot-i8-e2e20261210c112')
HIST={'gate':'cf29ae7529e2c613cbcbb3789a2651b9728117a65f546cefb2588ecd457b2b5e','receipt':'b12fe3087b62164b2399699a2903c5bf2a67b31a7acef157910fff104d6ebdc0'}
PLAN_SHA='ba36c6d58bf84a582b9090678ff955c5e3dbeefda1051a6b95e434020d4bb42e'
STEPS,LIMIT,MARGIN=2,2100,2240
HEADS={'video':([11200,96],'11ccee8f71bafdbf48acbb56c166e21f40f3dd95b6259156588efb898a15e404'),'audio':([356,32],'c7aec4cceb07e8878b84db577b2a1971d2c4ea4e8405c16a172b5566b21579bd')}
REQUEST='868ff31c3f8a699d43aaa91e0f7199c651ec858538a4b0dad61c3c4c6b3cafb1'
FILE='scheduling_minimax_h3_euler_ancestral.py';SCHED_SHA='22ab433f414e2a7874768cb87c973463c2b1be6760e57a134e41969cd21d20aa'
METHOD='19247b7cb4da811d91db8bca42b979829e6531295eb6302cf390aa6103760f41'
RF='minimax_h3_rf_v_to_x0';EULER='minimax_h3_euler_eta0_step';MATH={RF:'c596d17c92baf268369be693d88acbc312e9efa6b6d75246356878b177cc9f1c',EULER:'772b599425fdba2fc932b1d0bcbe9f4fa8047cfc585365c90e1623e5334bafff'}
KEYS=('_STEP_AUDIO_NOISE_PRED','_STEP_BRANCH','_STEP_SIGMAS_VIDEO','_STEP_SIGMAS_AUDIO','_STEP_AUDIO_ROWS','_STEP_COND_ANCHOR','_STEP_AUDIO_ANCHOR','_STEP_VIDEO_EDIT','_STEP_AUDIO_EDIT','MINIMAX_H3_IMGVID_COND_TIMESTEP','MINIMAX_H3_AUDIO_REF_COND_TIMESTEP')
TABLES={'video':'9f5aed90908ca1571d5d00365722d83dbf5b37c02c7e9782ec6bfb9c32361f53','audio':'acef7cee872f06e6f2a8f88c092e9d5b827ea91f33ed2f9c37636b61aa5b5643'}


def check_receipt(receipt):
    need(c112.sh(receipt)==HIST['receipt'],'original C112 receipt differs from independent readback')
    return positive(c112.front.parse(receipt))


def positive(r):
    need(r['completed'] is True and r['phase']=='returned_one_local_positive_no_update' and r['actual_positive_model_returns']==1 and r['sampler_updates']==r['completed_clips']==0 and r['cuda_compared'] is r['stock_tp_pipeline'] is r['full_clip'] is False,'positive C112 required; no action')
    need(r['run_id']==r['parent']==c112.RUN and r['request_sha256']==c112.validate_request(r['request'])==REQUEST and r['runtime']['process_math_modes_restored'] is True and r['runtime']['device_scope']=='Ascend910A/physical0' and r['historical_receipts']==c112.PINS and r['native_source_ids']==c112.NATIVE,'different original scope/worker/source/request')
    w=r['walk'];chain=w['first_input_live_sha256'];need(w['int8_launches']==2600 and w['raw_c79_launches']==45 and w['tail_dense_calls']==5 and w['tail_wide_mm']==141960 and len(w['layers'])==50,'incomplete original path')
    for i,z in enumerate(w['layers']):
        need(z['index']==i and z['input_sha256']==chain and z['output_sha256']!=chain and z['domain']['certified'] is True and z['successful_int8_launches']==52 and z['tiles']==dict.fromkeys(('qkv','out','fc1','fc2'),13) and all(z[k]['passed'] is True and z[k]['violations']==0 and z[k]['words']==3328 for k in ('tree','vector')),'incorrect original layer '+str(i));chain=z['output_sha256']
    need(chain==w['last_live_sha256'] and all(w[k]==dict(sha256=h,shape=shape,finite=True,dtype='FP32') for k,(shape,h) in HEADS.items()),'missing original positive head bytes');return r


def admission(receipt,gate,pins):
    need(pins==HIST and c112.sh(gate)==HIST['gate'],'original C112 receipt/gate do not match preregistration');r=check_receipt(receipt);g=c112.front.parse(gate);need(g['run_id']==c112.RUN and g['sources']['c112_local_first_forward.py']==C112 and g['scope']=='convrot_ts58_card0_c112','different C112 execution gate');return r


def reviewed_plan(raw):
    need(c112.sh(raw)==PLAN_SHA,'wrong C119 admission digest');p=c112.front.parse(raw);need(p==dict(c112_original=HIST,scope='c119-original-euler-local-prefix',request_sha256=REQUEST,steps=STEPS),'unqualified C119 two-step admission');return p


def _fn_hash(raw,node):return hashlib.sha256(b'\n'.join(raw.splitlines()[node.lineno-1:node.end_lineno])).hexdigest()


def _ops(t,pp,raw,mm,math_file,math_raw):
    """No edits to the native function bodies. Use their exact installed globals."""
    tree=ast.parse(raw);method=n._one_type_method(raw,'MiniMaxH3Pipeline','step_scheduler');need(_fn_hash(raw,method)==METHOD,'unreviewed R437 state transition');cs=c112.constants(tree,KEYS);gl=dict(torch=t,**cs)
    for name,h in MATH.items():
        node=c112.one_def(ast.parse(math_raw),name);need(_fn_hash(math_raw,node)==h,'unreviewed native update arithmetic');gl[name]=n._fn(getattr(mm,name),mm,math_file,name)
    sched=c112.exact_fn(c112.one_def(tree,'_minimax_h3_step_schedule'),pp,gl);advance=c112.exact_fn(method,pp,gl);return NS(schedule=sched,advance=advance,keys=cs)


def load(t,auth):
    need(auth() is True and Path(__file__).resolve().parent==ROOT==Path.cwd() and t.is_inference_mode_enabled() and int(t.npu.current_device())==0,'fresh private C119 required');pp,raw=n._file(n.R437,'pipeline_minimax_h3.py',c112.NATIVE['pipeline_minimax_h3.py']);p,b=n._file(n.R437,FILE,SCHED_SHA);importlib.import_module(n.MOD+'.'+FILE[:-3]);mm=n._module(FILE[:-3],p);need(mm._FINITE_CHECK is True,'native safety checks disabled');return _ops(t,pp,raw,mm,p,b)


def _capture_front(t,src,rows,auth,c110,r):
    # No edits to the pack, clock or branch constructor: observe the actual
    # native initial state tokens on the SAME and ONLY C112 preparation.
    keep={};view=NS(**vars(src))
    def build(*a,**kw):
        d=src.build(*a,**kw);need(not keep,'duplicate original build');keep.update(branch=d['branch'],sv=d['sigmas_video'],sa=d['sigmas_audio']);return d
    def init(*a,**kw):
        values=src.init(*a,**kw);need(len(keep)==3 and keep['branch'] is kw['positive'] and values[3] is None,'duplicate or unsupported anchor state');keep.update(video=values[0],audio=values[1],anchor=values[2]);return values
    view.build=build;view.init=init;media,md,clock=c112.pack_first(t,view,c110,rows,auth,r);need(set(keep)=={'branch','sv','sa','video','audio','anchor'} and t.equal(keep['anchor'],media[0]) and t.equal(keep['audio'],media[1]) and t.equal(keep['video'][700:],media[2]),'actual first packet not captured');return NS(**keep),media,md,clock


@contextmanager
def _head_tap(t,ref,branch,keep,auth):
    """Observe instance-local ._lin returns, while original .finish runs intact."""
    head=ref._head;handles=[]
    def wrap(*args,**kwargs):
        io=head(*args,**kwargs);need(not handles and '_lin' not in vars(io),'unexpected secondary head loader');op=io._lin;handles.append(io)
        def line(name,x):
            y=op(name,x)
            if name in ('final_layer.video_out','final_layer.audio_out'):
                role=name.split('.')[-1][:-4];w,idx=(96,branch.img_pos_dev) if role=='video' else (32,branch.audio_pos_dev);need(role not in keep and auth() and y.dtype==t.float32 and y.device==idx.device and tuple(y.shape)==(branch.seq_len,w),'unqualified full final projection');keep[role]=y.index_select(0,idx).contiguous()
            return y
        io._lin=line;return io
    try:ref._head=wrap;yield
    finally:
        for io in handles:del io._lin
        ref._head=head


def _certify(t,old,new,v,curr,nxt):
    # Different, algebraically equivalent direct signed dt*v oracle; never
    # used by the state transition. Conservative absolute first-order FP32
    # roundoff scale includes |v| (native ratio subtraction near 1). Every
    # component, not a sample; no weight/activation dump or CPU update.
    need(1>=curr>nxt>=0 and old.dtype==v.dtype==new.dtype==t.float32 and old.shape==v.shape==new.shape and old.device==v.device==new.device,'invalid native update interval or rows');dt=curr-nxt;ref=old+dt*v;err=(new-ref).abs();scale=old.abs()+v.abs()*(1+curr)+new.abs()+1.;bound=scale*(8*2**-23);need(bool(t.isfinite(ref).all()&t.isfinite(scale).all()&t.isfinite(new).all()) and bool((err<=bound).all()),'original R437 update fails independent signed FP32 delta');different=int((new!=old).sum().item());need(different>0,'unchanged returned target');return dict(words=old.numel(),changed=different,delta=dt,max_abs=float(err.max().item()),max_normalized=float((err/bound).max().item()))


def _state(ops,cap):
    cs=ops.keys
    return NS(step_index=0,latents=cap.video,extra={cs['_STEP_SIGMAS_VIDEO']:cap.sv,cs['_STEP_SIGMAS_AUDIO']:cap.sa,cs['_STEP_BRANCH']:cap.branch,cs['_STEP_AUDIO_ROWS']:cap.audio,cs['_STEP_COND_ANCHOR']:cap.anchor,cs['_STEP_AUDIO_ANCHOR']:None})


def _advance(t,ops,state,full_v,full_a,returned,clock,auth):
    idx=state.step_index;k=ops.keys;br=state.extra[k['_STEP_BRANCH']];v=state.latents;a=state.extra[k['_STEP_AUDIO_ROWS']];anchor=state.extra[k['_STEP_COND_ANCHOR']];vm=br.update_mask_dev;am=br.audio_update_mask_dev;sch=ops.schedule(state);ap=k['_STEP_AUDIO_NOISE_PRED'];roundf=lambda x:struct.unpack('<f',struct.pack('<f',x))[0]
    need(auth() is True and idx in (0,1) and ap not in state.extra and br.locked_audio_rows is None and state.extra[k['_STEP_AUDIO_ANCHOR']] is None and not any(state.extra.get(k[x]) is not None for x in ('_STEP_VIDEO_EDIT','_STEP_AUDIO_EDIT')),'duplicate, unsupported, or expired update');need(tuple(map(roundf,[sch[s] for s in n.CLOCK_ARGS[:3]]))==tuple(clock),'velocity was computed at different observed branch clocks');need(tuple(vm.shape)==(len(v),) and tuple(am.shape)==(len(a),) and vm.dtype==am.dtype==t.bool and bool(am.all()) and full_v.shape==v.shape and full_a.shape==a.shape and full_v.device==vm.device==v.device==full_a.device==am.device==a.device and full_v.dtype==full_a.dtype==a.dtype==v.dtype==t.float32 and bool(full_v.isfinite().all()&full_a.isfinite().all()),'native scheduler needs genuine complete FP32 media velocity planes');need(t.equal(full_v[vm],returned[0]) and t.equal(full_a[am],returned[1]) and t.equal(v[~vm],anchor),'velocities or anchors differ from model handoff')
    sv=v.clone();sa=a.clone();av=anchor.clone();state.extra[ap]=full_a
    # Real exact step_scheduler both pops the audio token and advances index.
    # No exception recovery/retry: controller terminates if original consumes
    # a token but subsequently fails. Mutated native state must not be reused.
    ops.advance(None,state,full_v);nv=state.latents;na=state.extra[k['_STEP_AUDIO_ROWS']];need(auth() and state.step_index==idx+1 and ap not in state.extra and nv.data_ptr()!=v.data_ptr() and na.data_ptr()!=a.data_ptr() and t.equal(v,sv) and t.equal(a,sa) and t.equal(anchor,av) and t.equal(nv[~vm],av),'failed immutable inputs/re-pin/consumption/count');return {role:_certify(t,old,new,vel,sch['sigma_'+role],sch['sigma_'+role+'_next']) for role,old,new,vel in [('video',sv[vm],nv[vm],returned[0]),('audio',sa[am],na[am],returned[1])]}


def _repack(t,ops,st,ref_md):
    k=ops.keys;br=st.extra[k['_STEP_BRANCH']];sch=ops.schedule(st);roles={r:sch[r] for r in n.CLOCK_ARGS};a=st.extra[k['_STEP_AUDIO_ROWS']];v=st.latents;anchor=st.extra[k['_STEP_COND_ANCHOR']];f=br.forward_kwargs(video_rows=v,audio_rows=a,**roles);x=f['x'].reshape(br.seq_len,96);y=f['audio_x'].reshape(br.seq_len,32);need(t.equal(x[br.img_pos_dev],v) and t.equal(y[br.audio_pos_dev],a) and t.equal(v[:700],anchor),'second native scatter does not bind updated records');need(t.equal(x[br.used_len:],br.x_base[0,br.used_len:]) and t.equal(y[br.used_len:],br.audio_x_base[0,br.used_len:]),'padded scratch mutated');pos=f['img_position_ids'].reshape(br.seq_len,3).float().contiguous();need(t.equal(pos,ref_md['position_ids']),'changed request positions')
    ids=f['inverse_indices'].reshape(-1).detach().cpu();ti=f['unique_timesteps'].detach().cpu();clocks=tuple(t.tensor([roles[z] for z in n.CLOCK_ARGS[:3]],dtype=t.float32,device='cpu').tolist());need(ids.dtype==t.int64 and ti.dtype==t.float32 and tuple(ids.shape)==(12992,) and ti.tolist()==sorted(set(clocks)),'unsupported native role set');timeval=ti[ids];segments=[]
    for start,end,_,mod in ref_md['segments']:
        role=2 if 734<=start<1434 else 1 if 1434<=start<1790 else 0;need(bool((timeval[start:end]==clocks[role]).all()),'second native branch did not dispatch expected role');segments.append((start,end,ids[start].item(),mod))
    return (x[734:1434].contiguous(),y[1434:1790].contiguous(),x[1790:12990].contiguous()),dict(live=br.used_len,segments=tuple(segments),times=tuple(ti.tolist()),position_ids=pos),clocks


def private_original(c,auth):
    # Never read the historical C112 evidence from the new execution root.
    need(auth() is True and ROOT==Path.cwd()==Path(__file__).resolve().parent and c.private_dir(ROOT) and c.private_dir(HIST_ROOT) and HIST_ROOT==c112.ROOT!=ROOT,'private real C119/C112 roots required')
    g=c112.front.parse(c.read_small(ROOT/'execution-gate.json',16384,private=True));plan=c.read_small(ROOT/'c119-admission.json',16384,private=True);a=reviewed_plan(plan);src=g['sources']
    need(g['run_id']==RUN and g['scope']=='convrot_ts58_card0_c119' and src['c119-admission.json']==PLAN_SHA and src['c112_local_first_forward.py']==C112 and src['c119_native_update.py']==c112.sh(c.read_small(Path(__file__),131072,private=True)),'bad C119 receipt-pinning gate')
    rp=c.read_generated(HIST_ROOT/'receipt.json',1<<20,root=HIST_ROOT);gp=c.read_small(HIST_ROOT/'execution-gate.json',16384,private=True);r=admission(rp,gp,a['c112_original']);orig_src=c112.front.parse(gp)['sources']
    need(len(orig_src)==76 and all(src.get(k)==v for k,v in orig_src.items() if k!='round43_cases.py'),'historical C112 manifest drift');return r,STEPS


def _local_body(fn):
    # Rebind only private working-root & milestone labels for identical frozen
    # function bytecode. Never mutate c112.ROOT, c112.RUN or any predecessor.
    from types import FunctionType
    need(fn in (c112.condition,c112.originals) and HIST_ROOT==c112.ROOT and c112.RUN=='e2e20261210c112','invalid C112 source identity');return FunctionType(fn.__code__,{**fn.__globals__,'ROOT':ROOT,'RUN':RUN},fn.__name__,fn.__defaults__,fn.__closure__)


def produce(t,c,auth,controls,save):
    private_original(c,auth);return _local_body(c112.condition)(t,auth,save,controls)


def run_prefix(t,npu,lib,c,rows,controls,auth,deadline,r):
    """Fresh registered controller calls produce() once; no persisted state.
    Rechecks original pins before any model call. Step count (one/two) comes
    from the sealed new gate, never from C110's number of sigma boundaries.
    """
    original,steps=private_original(c,auth);need(r['run_id']==RUN and r['actual_positive_model_returns']==r['sampler_updates']==0 and t.is_inference_mode_enabled() and t.npu.current_device()==0,'wrong initial C119 state');import c100_tail_precision as m
    src=c112.preparing(t,auth);ops=load(t,auth)
    cap,media,md,clocks=_capture_front(t,src,rows,auth,controls['c110']['setup'],r);need(all(n._sigmas(s)['sha256']==TABLES[role] for role,s in [('video',cap.sv),('audio',cap.sa)]) and all(original[key]==r[key] for key in ('native_tables','model_role_f64le','inverse_sha256','unique_f32le','position_fp32_sha256','augmented_anchor_sha256','live_noise')),'first request/branch witness not reproduced');state=_state(ops,cap);evidence=r['steps']=[];gc.collect();t.npu.synchronize()
    for idx in range(steps):
        need(auth() and time.monotonic()+500*(steps-idx)<deadline and state.step_index==idx,'inadequate admitted time, do not start another walk');row=dict(index=idx,walk={});evidence.append(row);full={}
        with _head_tap(t,m.ref,cap.branch,full,auth):ret=c112.evaluate(t,npu,lib,ROOT,auth,controls,rows,media,md,clocks,row['walk'])
        r['actual_positive_model_returns']+=1;need(set(full)=={'audio','video'} and (idx or all(row['walk'][name]==original['walk'][name] for name in ('video','audio'))),'missing full head planes or first velocity changed');row['native_update']=_advance(t,ops,state,full['video'],full['audio'],ret,clocks,auth);r['sampler_updates']+=1;del full,ret
        media,md,clocks=_repack(t,ops,state,md);row['next_step_index']=state.step_index;row['next_native_clocks_f32le']=n._fp_words(clocks);row['next_targets']=[m.ref.fp32_receipt(t,u) for u in (media[2],media[1])];need(auth() and time.monotonic()<deadline,'expired after update')
    return state


def controls_for(c,auth):
    # Invoke C112's immutable *receipt* verifier with only its private root
    # and run id rebound. Its own c112-admission must still be staged byte-for-
    # byte: this does not create a false C112 marker or reauthorize that case.
    need(c112.sh(c.read_small(ROOT/c112.ADMISSION,16384,private=True))=='5dc570d4289739921d608bd8c3eaccf59d796ab43b0f347e5ebef98689f17333','inherited C112 admission changed');res,key=_local_body(c112.originals)(c,auth);need(key==REQUEST,'different original request');return res


def main():
    import argparse,ctypes,json,os,signal,sys,traceback,warnings
    import run_i8_micro as c,round43_cases as cases
    ap=argparse.ArgumentParser();ap.add_argument('--diagnostic',action='store_true',required=True);ap.parse_args();c.check_private_runtime_root(ROOT,__file__);need(c.read_small(ROOT/'launcher-started',64,private=True)==(RUN+'\n').encode(),'incorrect C119 launcher marker');c.write_new(ROOT/'attempt.json',json.dumps({'run_id':RUN,'pid':os.getpid()}).encode());signal.signal(signal.SIGTERM,c.stop_on_term);start=time.monotonic()
    r=dict(run_id=RUN,request_sha256=REQUEST,phase='admission',completed=False,actual_positive_model_returns=0,sampler_updates=0,completed_clips=0,runtime={},full_clip=False,production_admitted=False,cuda_compared=False,effective_generation_nfe=None)
    def save(name,data):
        b=(json.dumps(data,sort_keys=True,allow_nan=False,separators=(',',':'))+'\n').encode();need(len(b)<262144,'unbounded receipt');c.write_new(ROOT/(name+'.json'),b)
    try:
        from round43_guard import verified
        auth=verified(ROOT,'c119');orig,count=private_original(c,auth);need(count==STEPS and cases.CASES['c119'][:3]==('c119_native_update',LIMIT,MARGIN) and cases.parent('c119')==RUN,'wrong case, parent or independent two-step budget');ctrl=controls_for(c,auth);deadline=start+LIMIT;r.update(requested_prefix=count,c119_admission_sha256=PLAN_SHA,c112_original=dict(HIST));r['first_velocity_sha256']={k:orig['walk'][k]['sha256'] for k in ('video','audio')};so=c.RUNTIME/'site/sentencepiece.libs/libgomp-dcaa4144.so.1.0.0';need(c.digest(c.read_small(so,4<<20))=='611ff644ca35d5ea3f8442f539fc1e85b396507e4cf04cf2e2518f4d1e207a43','incorrect OpenMP');omp=ctypes.CDLL(str(so),mode=ctypes.RTLD_GLOBAL);sys.path.insert(1,str(c.RUNTIME/'omni'))
        def execute(t,npu,p,k,l,lib):
            need(time.monotonic()+850+500*count<deadline and auth(),'insufficient budget for the registered prefix');r['phase']='native_source_preflight';load(t,auth);r['phase']='real_conditioning';rows=produce(t,c,auth,ctrl,save);r['phase']='prefix';run_prefix(t,npu,lib,c,rows,ctrl,auth,deadline,r);need(r['actual_positive_model_returns']==r['sampler_updates']==count and auth(),'incomplete native prefix')
        with warnings.catch_warnings():
            warnings.filterwarnings('error',message=r'(?is).*(fallback|fall\s*back|not.*supported).*CPU.*');c.with_checked_runtime(r['runtime'],c.SDK.resolve(strict=True),execute)
        need(auth() and time.monotonic()<deadline and r['runtime']['process_math_modes_restored'],'expired or un-restored runtime');r.update(completed=True,phase='verified_local_positive_prefix_no_decode')
    except Exception as e:
        r.update(error_type=type(e).__name__,error=str(e)[:700],location=[f'{Path(f.filename).name}:{f.name}:{f.lineno}' for f in traceback.extract_tb(e.__traceback__)[-8:]]);c.write_new(ROOT/'private-error.txt',traceback.format_exc()[-9000:].encode())
    r['wall_s']=time.monotonic()-start;save('receipt',r);return int(not r['completed'])

if __name__=='__main__':raise SystemExit(main())
