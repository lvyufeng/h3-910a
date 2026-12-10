"""C97: opt-in, cold setup + one audited warmup + three synchronized 50-block calls.
Real C51/C92 post-refiner fixture, both input/output heads, no sampler, text
encoder, VAEs, mux, trained-data quality or CUDA comparison. Source alone is
never permission: two independently pinned completed parents mandatory. No
cached hidden states, packed weights, Q/K/V, bounds or outputs across calls.
"""
from __future__ import annotations
import argparse,ctypes,json,math,os,signal,statistics,struct,sys,time,traceback,warnings
from contextlib import ExitStack
from pathlib import Path
if __package__:from . import c92_certified_domain as cert, c93_guard_witness as scanned
else:import c92_certified_domain as cert, c93_guard_witness as scanned
core,c,ls,ref,need=cert.core,cert.c,cert.ls,cert.ref,cert.need
RUN='e2e20261210c97';ROOT=core.folder('c97');ADMISSION='c97-admission.json';LIMIT,MARGIN=900,1040
SCAN_PINS={'c93_gate':'8b7676ba4510b59d634a03f2ed7977320960ddda72f43f85fac33e7e828aed33','c93_receipt':'307c5b1bf6b759ea5d44aa1bc269d8866c34f53e2f604f9e90dce2b323cb801d'}
PASS=('qualification_warmup','warm_1','warm_2','warm_3');H2D=15494369280;N,L,D=core.N,core.L,core.D

def record(tag,row):
    b=cert.prev.encode(row);need(len(b)<262144,'oversize C97 receipt');c.write_new(ROOT/(tag+'.json'),b)

def admission(raw,pin):
    need(core.is_sha(pin) and core.h(raw)==pin and len(raw)<=4096,'C97 unbound external admission');
    def unique(p):
        d=dict(p);need(len(p)==len(d),'duplicate pin');return d
    d=json.loads(raw,object_pairs_hook=unique);need(isinstance(d,dict) and set(d)==set(SCAN_PINS)|{'c92_gate','c92_receipt'} and all(core.is_sha(v) for v in d.values()) and len(set(d.values()))==4 and all(d[k]==v for k,v in SCAN_PINS.items()),'missing/mismatched external C92/C93 identities');return d

def check_c92(r):
    need(r['completed'] is True and r['run_id']==cert.RUN and r['phase']=='two_audited_primary_returns' and r['reviewed']==cert.PINS and r['actual_full_returns']==2 and r['generation_nfe']==0 and r['runtime']['process_math_modes_restored'] is True,'HOLD: C92 did not qualify two complete 50-layer returns')
    need(r['successful_int8_launches']==5200 and r['total_raw_fa_launches']==100 and r['input_live_sha256']==core.PRE and r['head_weight_sha256']=={k:v[2] for k,v in ref.dit.PINS.items()} and r['fixture_seed']==ref.SEED,'C92 actual execution identity');ref.check_plan(r['packing']);need(set(r['walks'])=={'first','repeat'},'incomplete C92 walks');x,y=r['walks']['first'],r['walks']['repeat'];core.compare_walks(x,y)
    for w in (x,y):
        need(w['h2d_bytes']==H2D and w['c89_replayed_layers']==45 and w['successful_int8_launches']==2600 and w['peak_reserved']<=ref.LIMIT,'C92 coverage changed')
        for z in w['layers']:
            d=z['domain'];need(d['certified'] is True and d['limit']==cert.LIMIT_QK and 0<=d['cube_upper']<=cert.LIMIT_QK and z['score_abs_bound']==d['cube_upper'],'invalid C92 certificate')
        need(w['layers'][45]['input_sha256']==cert.STOP and w['layers'][45]['domain']['method']!='global' and w['layers'][45]['domain']['legacy_global']>cert.LIMIT_QK,'wrong primary stream/domain switch')
    need(all(a['domain']==b['domain'] for a,b in zip(x['layers'],y['layers'])),'C92 domain replay mismatch');return r

def check_c93(r):
    need(r['run_id']==scanned.RUN and r['completed'] is True and r['disposition']=='KEEP_PRIVATE_GUARD' and r['c90_object']==scanned.OBJ and r['c90_metadata']==scanned.META and r['c90_receipt']==scanned.C90 and r['process_math_modes_restored'] is True,'HOLD: C93 not qualified')
    # C93 serialized the witnesses with sorted JSON keys, but its verdict lists
    # preserve probe execution order. Reconstruct that original order explicitly.
    order=('torch_raw_q_snan',*scanned.CASES);need(set(r['witnesses'])==set(order),'C93 witness corpus differs');v=scanned.decision({k:r['witnesses'][k] for k in order});need(v==r['witness_verdict'] and v['candidate_witnesses_qualified'] is True and not v['scan_mismatches'] and not v['injection_mismatches'],'invalid C93 witnesses')

def collect(auth):
    import round43_cases as cases
    srcs=set(cases.files('c92'))|set(cases.files('c93'))|{ADMISSION,'c97_warm_dit.py'};need(cases.parent('c97')==cert.RUN and cases.CASES['c97'][:3]==('c97_warm_dit',LIMIT,MARGIN) and set(cases.files('c97'))==srcs and auth() is True,'C97 unbound to C92 fresh parent/complete manifest');g=json.loads(c.read_small(ROOT/'execution-gate.json',16384,private=True));s=cert.prev.bind_gate(g,'c97',cert.RUN,cases.comment('c97'),{});need(set(s)==srcs,'C97 source ledger mismatch');pins=admission(c.read_small(ROOT/ADMISSION,4096,private=True),s[ADMISSION]);docs={}
    for key,parent in [('c92',cert.RUN),('c93','e2e20261210c85')]:
        root=core.folder(key);prior=core.original(c.read_generated(root/'execution-gate.json',16384,root=root),pins[key+'_gate']);ps=cert.prev.bind_gate(prior,key,parent,cases.comment(key),{});need(set(ps)==set(cases.files(key)) and all(s[name]==dig for name,dig in ps.items() if name!='round43_cases.py'),'source mismatch '+key);docs[key]=core.original(c.read_generated(root/'receipt.json',262144,root=root),pins[key+'_receipt'])
    check_c93(docs['c93']);need(auth() is True,'expired while authenticating');return pins,check_c92(docs['c92'])

def primary_bound(codes):
    """Reject raw/scaled/valid/padded nonfinites; never admit by rounded product."""
    need(isinstance(codes,(list,tuple)) and len(codes)==5 and all(type(x) is int and 0<=x<0x7c00 for x in codes),'nonfinite raw/scaled Q/K/V or corrupt scan');qm,km=[scanned.ieee(codes[i])[1] for i in (1,2)];s=cert.D*cert.units(qm)*cert.units(km);return cert.cube_bound(s),qm,km

def checked_domain(t,qv,k,v,scan,auth):
    scaled=(qv*core.raw.q65.SCALE).contiguous();codes=scan.read(qv,scaled,k,v);bound,qm,km=primary_bound(codes)
    if bound<=cert.LIMIT_QK:return scaled,dict(method='global',limit=cert.LIMIT_QK,legacy_global=qm*km*D,scaled_q_max=qm,live_k_max=km,cube_upper=cert.upfloat(bound),certified=True,extra_extrema_d2h_bytes=0)
    # For rejected global bound, apply original C92 exact per-head/channel or
    # per-tile certificate to this invocation's live tensors. Never use a prior
    # bound or output for a new layer, or accept a loose/global score <=16384
    # when its upward-enveloped cube result exceeds 16384.
    d={};cert.certify(t,scaled,k,auth,d,live=L);need(d['certified'] is True and d['method']!='global' and d['cube_upper']<=cert.LIMIT_QK,'refined C92 proof missing');return scaled,d

class Primary(core._Primary):
    def __init__(self,t,npu,lib,handle,auth,scan,reference):
        super().__init__(t,npu,lib,handle,auth,reference[0]['layer0_full_live_fa_sha256']);self.scan=scan;self.rows=reference;self.calls=0
    def forward(self,idx,qv,k,v,pad,qualify):
        t=self.t;ng=t.npu;need(self.auth() is True and int(ng.current_stream().npu_stream)==self.stream and pad==2 and all(x.device==t.device('npu:0') and x.dtype==t.float16 and tuple(x.shape)==core.raw.G.shape and x.is_contiguous() for x in (qv,k,v)),'wrong primary call');scaled,domain=checked_domain(t,qv,k,v,self.scan,self.auth);need(domain['certified'] and domain['cube_upper']<=cert.LIMIT_QK,'failed domain')
        for name,x in zip(('q','k','v'),(scaled,k,v)):core.raw.f64.copy_to_nz(x,self.buf[name],core.raw.G)
        del scaled;self.buf['o'].fill_(float('nan'));self.buf['l'].fill_(float('nan'));tr={};args=(self.handle,core.SYMBOL.encode(),32,*(self.buf[z].data_ptr() for z in core.raw.f64.BODY));core.raw.f64.FenceBridge(self.lib,ng.synchronize,args,self.stream,before=True,after=True,trace=tr).fa910a_launch(*args,ctypes.c_void_p(self.stream));ng.synchronize();y=core.raw.f64.torch_unpack(self.buf['o'],core.raw.G);need(tr==dict(pre_torch_fence=True,pre_raw_stream_sync_rc=0,launch_rc=0,post_raw_stream_sync_rc=0) and bool(y.isfinite().all()) and bool(self.buf['l'].isfinite().all()),'nonfinite/incomplete FA');self.calls+=1
        if qualify:
            import numpy as np
            b=self.rows[idx];need(domain==b['domain'],'different C92 fresh domain/certificate');gold=core.fixed.fixed(t,qv,k,v,core.ANCHORS,L,core.raw.q65.SCALE).cpu().contiguous().numpy();obs=t.stack([y[0,hd,i] for hd,i in core.ANCHORS]).cpu().contiguous().numpy();metrics=core.raw.q65.metrics(np,obs,gold,'real');need(metrics['passed'] and metrics['words']==len(core.ANCHORS)*D and core.h(obs)==b['sample_sha256'] and core.h(gold)==b['reference_sha256'],'C92/oracle mismatch at '+str(idx))
            if idx==0:
                import hashlib
                h=hashlib.sha256()
                for hd in range(core.H):h.update(y[0,hd,:L].detach().cpu().contiguous().numpy())
                need(h.hexdigest()==self.first_fa,'C79 layer0 output changed')
        return y,domain

def fixed_inputs(t,p):
    g=t.Generator(device='cpu').manual_seed(ref.SEED);dev=t.device('npu:0');l=p.layout;dims=((l.text,5376),(l.cond,96),(l.audio,32),(l.video,96));data=[(t.randn(shape,generator=g,device='cpu',dtype=t.float32).to(dev)*.125).contiguous() for shape in dims];sg=.437;bs=sg/(12.+sg*(1.-12.));md,cl=p.step(1.-sg,1.-3.*bs/(1.+2.*bs),.999,p.position_on(dev));return data,md,cl

def run_once(t,st,io,disp,p,inputs,md,cl,op,w,refwalk,*,qualify):
    ng=t.npu;start_int=len(disp.calls);scan=op.scan;start_guard=scan.calls;start_fa=op.calls;in0=st.stats['h2d_bytes'];fills=st.stats['fills'][:];a0=st.stats['layout_read_pack_s'];h0=st.stats['h2d_submit_sync_s'];ng.reset_peak_memory_stats(0);need(op.auth(),'expired');ng.synchronize();start=time.perf_counter_ns()
    h=io.embed(p.layout,*inputs);aux=core.fixture.prepare_inputs(t,st,h,md);ng.synchronize();entry=time.perf_counter_ns()
    if qualify: need(core.residual_words(t,h)[0]==core.PRE,'C51 initial residual mismatch')
    w['layers']=layers=[]
    for i in range(50):
        need(op.auth(),'expired mid-walk');row={'index':i};layers.append(row);k0=len(disp.calls);f0=op.calls;b0=scan.calls;dom=[];t0=time.perf_counter_ns()
        def att(qv,k,v,n_pad):
            need(not dom and tuple(disp.calls[k0:])==core.KERNEL_ORDER[:13],'lost QKV slab');result,d=op.forward(i,qv,k,v,n_pad,qualify);dom.append(d);return result
        with st.layer(i) as layer:y,_,counts=core.lb._once(t,layer,h,*aux,att,tile=1024,collect=False,poison=False)
        t1=time.perf_counter_ns();need(op.calls==f0+1 and scan.calls==b0+1 and len(dom)==1 and tuple(disp.calls[k0:])==core.KERNEL_ORDER and counts==dict.fromkeys(core.lb.OPS,13),'per-layer dispatch mismatch');row.update(synchronized_layer_ns=t1-t0,guard_launches=1,fa_launches=1,int8_launches=52,domain=dom[0]);h=y
        if qualify:
            lh,ah=core.residual_words(t,h);need((lh,ah)==(refwalk['layers'][i]['output_sha256'],refwalk['layers'][i]['all_rows_sha256']),'different residual block '+str(i));row.update(output_sha256=lh,all_rows_sha256=ah,independent_reference_and_sample_match=True)
    ng.synchronize();through=time.perf_counter_ns();v,a=io.finish(p.layout,h,cl);ng.synchronize();end=time.perf_counter_ns()
    # Only here, AFTER the whole-pass clock, hash the final residual and actual
    # returned dual logits. Hidden and outputs are released, never future inputs.
    lh,ah=core.residual_words(t,h);vv=ref.fp32_receipt(t,v);aa=ref.fp32_receipt(t,a);need((lh,ah)==(refwalk['layers'][-1]['output_sha256'],refwalk['layers'][-1]['all_rows_sha256']) and (vv,aa)==(refwalk['video'],refwalk['audio']),'returned final residual/FP32 logits differ from original C92');hf=st.stats['h2d_bytes']-in0;fg=[a-b for a,b in zip(st.stats['fills'],fills)]
    w.update(wall_ns=end-start,input_head_and_metadata_ns=entry-start,backbone_ns=through-entry,output_heads_ns=end-through,video=vv,audio=aa,final_live_sha256=lh,final_all_sha256=ah,guard_launches=scan.calls-start_guard,int8_launches=len(disp.calls)-start_int,fa_launches=op.calls-start_fa,h2d_bytes=hf,fills=fg,layout_read_pack_s=st.stats['layout_read_pack_s']-a0,h2d_submit_sync_s=st.stats['h2d_submit_sync_s']-h0,peak_reserved=ng.max_memory_reserved(0),peak_allocated=ng.max_memory_allocated(0),per_layer_word_audit=qualify);need(0<w['wall_ns']==sum(w[z] for z in ('input_head_and_metadata_ns','backbone_ns','output_heads_ns')) and (w['int8_launches'],w['guard_launches'],w['fa_launches'])==(2600,50,50) and fg==[0]*10+[1]*40 and hf==H2D and w['peak_reserved']<=ref.LIMIT,'full call counter/memory mismatch')

def summary(passes):
    need(tuple(passes)==PASS and passes[PASS[0]]['per_layer_word_audit'] is True,'missing qualification warmup/complete samples');xs=[]
    for tag in PASS[1:]:
        v=passes[tag];need(v['per_layer_word_audit'] is False and v['wall_ns']>0 and (v['int8_launches'],v['fa_launches'],v['guard_launches'],v['h2d_bytes'])==(2600,50,50,H2D),'invalid warm sample');xs.append(v['wall_ns'])
    return dict(samples_s=[v/1e9 for v in xs],median_s=statistics.median(xs)/1e9,qualified_warmup_s=passes[PASS[0]]['wall_ns']/1e9,warmup_in_median=False,complete_positive_fixture_returns_including_warmup=4,per_request_P95_available=False,whole_clip_comparison=False)

def measure(t,npu,lib,auth,pins,hist,r,deadline):
    import conditioning as con
    need(auth() and time.monotonic()+480<deadline,'insufficient time for four planned calls');ls.bp._runtime_guard(t);t.npu.set_option({'ACL_PRECISION_MODE':'must_keep_origin_dtype'});kwargs,tags,doc=con.prepare_c31_text(authorize=auth);p=ref.pf.prepare(t,kwargs['input_ids'],tags,doc);del kwargs,tags;need(p.receipt()==hist['packing'],'different primary fixture');r['packing']=p.receipt();r['phase']='stage_weights';start=time.monotonic();refwalk=hist['walks']['first'];passes=r['passes']={}
    with ExitStack() as xs,t.inference_mode(),warnings.catch_warnings():
        warnings.filterwarnings('error',message=r'(?is).*(fall\s*back|fallback|not.*supported).*CPU.*');obj=core.object_for({'pins':cert.PINS});_,fd=xs.enter_context(c.sealed_kernel_object(obj));fa=lib.fa910a_register(os.fsencode(fd),core.SYMBOL.encode());need(bool(fa),'C79 registration');del obj;scan=scanned.p.Scan(t,npu,lib,scanned.sealed(xs,lib),auth);disp=core._INT8Dispatch(lib);st=xs.enter_context(ls.open_store(t,npu,disp,authorize=auth,workspace_reserve_bytes=ref.RESERVE,process_limit_bytes=ref.LIMIT,verify_upload=False));need(st.stats['fills']==[1]*10+[0]*40 and st.stats['marker_count']==200 and st.stats['registrations']==4 and st.stats['full_sha256']==ls.bp.FULL_SHA,'incorrect 10+1 store');io=ref._head(st,t,auth);data,md,cl=fixed_inputs(t,p);need(list(md['times'])==hist['model_times'] and list(cl)==hist['head_clocks'] and core.h(md['position_ids'].cpu().contiguous().numpy())==ref.PACK_PINS['fp32_position_sha256'],'C92 metadata/clock mismatch');r['input_preparation_s']=time.monotonic()-start;op=Primary(t,npu,lib,fa,auth,scan,refwalk['layers']);r['memory_admission']=ls._memory(t,core.lb.workspace_bytes(N,N),ref.RESERVE,ref.LIMIT);guess=115.
        for i,tag in enumerate(PASS):
            need(auth() and time.monotonic()+(4-i)*guess+20<deadline,'insufficient time for complete planned calls');r['phase']=tag;w=passes[tag]={};run_once(t,st,io,disp,p,data,md,cl,op,w,refwalk,qualify=i==0);need(st.stats['fills']==[1]*10+[i+1]*40,'unexpected additional fill');record('pass-'+tag,w)
            if i>0:guess=max(guess,1.08*w['wall_ns']/1e9)
        r['staging']=st.stats;r['summary']=summary(passes);need(len(disp.calls)==10400 and scan.calls==op.calls==200 and auth(),'final ledger mismatch');r.update(actual_positive_model_returns=4,total_int8_launches=len(disp.calls),total_guard_launches=scan.calls,total_fa_launches=op.calls)
    need(auth() and time.monotonic()<deadline,'expired cleanup')

def main():
    pp=argparse.ArgumentParser(description=__doc__);pp.add_argument('--diagnostic',action='store_true',required=True);pp.parse_args();c.check_private_runtime_root(ROOT,__file__);need(c.read_small(ROOT/'launcher-started',64,private=True)==(RUN+'\n').encode(),'marker');c.write_new(ROOT/'attempt.json',cert.prev.encode(dict(run_id=RUN,pid=os.getpid())));signal.signal(signal.SIGTERM,c.stop_on_term);start=time.monotonic();r=dict(run_id=RUN,completed=False,phase='external_admission',full_clip=False,generation_nfe=0,actual_positive_model_returns=0,compiled=False,production_admitted=False,cuda_compared=False,scope='Full positive fixture one-call timing: fresh front embed+metadata, all 50 blocks and both heads; includes CPU repack, 40 H2D fills, fences, real bit scans, exact rounded Cube-domain and any per-head refinement. No text encoder/refiner, real network submission, sampling or decoder. First pass additionally validates all live+all-row hashes/independent FP32 row oracles; not a warm sample. No per-layer hash/oracle on the following three trials; output checks after clock.');
    try:
        from round43_guard import verified
        auth=verified(ROOT,'c97');need(auth(),'gate');pins,hist=collect(auth);r['pins']=pins;r['phase']='checked_runtime';so=c.RUNTIME/'site/sentencepiece.libs/libgomp-dcaa4144.so.1.0.0';need(c.digest(c.read_small(so,4<<20))==ref.OMP,'libgomp');_omp=ctypes.CDLL(str(so),mode=ctypes.RTLD_GLOBAL);sys.path.insert(1,str(c.RUNTIME/'omni'));r['runtime']={};c.with_checked_runtime(r['runtime'],c.SDK.resolve(strict=True),lambda t,n,p,k,l,lib:measure(t,n,lib,auth,pins,hist,r,start+LIMIT));need(auth() and r['runtime']['process_math_modes_restored'] is True,'runtime not restored');r.update(completed=True,phase='three_warm_full_fixture_returns')
    except Exception as e:r.update(completed=False,error_type=type(e).__name__,error=str(e)[:600]);c.write_new(ROOT/'private-error.txt',traceback.format_exc()[-8000:].encode())
    r['attempt_wall_s']=time.monotonic()-start;record('receipt',r);return int(not r['completed'])
if __name__=='__main__':raise SystemExit(main())
