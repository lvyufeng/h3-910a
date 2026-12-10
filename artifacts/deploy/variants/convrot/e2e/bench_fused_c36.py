"""C36 single-card diagnostic. No model service, no automatic retry.
On authorized private ROOT only: pinned python -s -B bench_fused_c36.py --one-attempt
Use the isolated C33 env, C32 fresh execution-gate schema, 0600 flat SOURCES,
exclusive launcher-started marker and an external 300s+10s timeout. Input/hash
checks, cold build, profile and all D2H are outside timed full projections.
"""
import argparse
import ctypes
import hashlib
import json
import os
from pathlib import Path
import signal
import statistics
import sys
import time
import traceback
import warnings
from contextlib import ExitStack, contextmanager

RUN_ID='e2e20261210c36'
ROOT=Path('/home/h3-convrot-i8-'+RUN_ID)
SCOPE='convrot_ts58_card0_fused_qkv_epilogue'
START='https://github.com/lvyufeng/h3-910a/issues/30#issuecomment-7577572560'
CANN='bbbda1c0f925b0e8673e8c83958d6bb333e0e7d3ed0eb389db1457d92b3c3b12'
SOURCES=('bench_fused_c36.py','run_resident_qkv.py','activation_lane.py','activation910a.py','bench_packed_qkv.py','static_weight_pack.py','tik_qkv_epilogue.py','run_i8_micro.py','real_qkv.py','real_qkv_inputs.py','qkv_i8_slab.py','packed_epilogue.py')
N,K,M=21504,5376,1024
clock=time.perf_counter
R={'schema':'h3.convrot.fused_c36/v1','run_id':RUN_ID,'scope':SCOPE,'completed':False,'phase':'preflight','shapes':{},'model_forwards':0,'collectives':0,'timing':'full resident real block0 QKV with repeated C02 diagnostic rows; not CUDA, production activations, or clip latency'}

class Refusal(RuntimeError): pass

def need(ok,code):
    if not ok: raise Refusal(code)

def digest(a): return hashlib.sha256(memoryview(a).cast('B')).hexdigest()

def host(t): return t.detach().cpu().contiguous().numpy()

def record(tag,obj):
    import run_i8_micro as c
    raw=(json.dumps(obj,sort_keys=True,allow_nan=False)+'\n').encode(); need(len(raw)<128*1024,'oversize_receipt'); c.write_new(ROOT/(tag+'.json'),raw)

def validate_epi(torch,npu,args,m):
    spec=((torch.int32,(N//16,m,16)),(torch.float32,(m,)),(torch.float32,(N,)),(torch.int8,(32,)),(torch.int16,(m,N)))
    intervals=[]
    for t,(dt,shape) in zip(args,spec,strict=True):
        p=t.data_ptr(); end=p+t.numel()*t.element_size()
        need(t.device==torch.device('npu:0') and t.dtype==dt and tuple(t.shape)==shape and t.layout==torch.strided and t.is_contiguous() and t.storage_offset()==0 and npu.get_npu_format(t) in (0,2) and p>0 and p%32==0 and all(end<=lo or hi<=p for lo,hi in intervals),'bad_epilogue_gm_operand'); intervals.append((p,end))

def launch(lib,h,s,stream,args):
    rc=lib.fa910a_launch(h,s,24,*(t.data_ptr() for t in args),stream); need(rc==0,'kernel_launch')

@contextmanager
def registered(c,lib,obj,meta,name,row):
    s=c.exact_kernel_metadata(obj,json.loads(meta),name,block_dim=24);span=c.device_kernel_span(obj,s)
    row.update(symbol=s,object_sha256=digest(obj),metadata_sha256=digest(meta),text_bytes=span.size)
    with c.sealed_kernel_object(obj) as (_,p):
        h=lib.fa910a_register(os.fsencode(p),s.encode('ascii'));need(bool(h),'sealed_registration');row['registered_from_sealed_bytes']=True
        yield h,s.encode('ascii')

def build(c,lib,tik,plat,m,row):
    import tik_qkv_epilogue as em
    d=ROOT/('build-m%d'%m); d.mkdir(mode=0o700); os.chdir(d); start=clock()
    try:
        t,name,ins,outs=em.emit_kernel(tik,plat,m)
        need(name=='h3_convrot_epi_m%d_n21504_r16c256_b24'%m and len(ins)==4 and len(outs)==1,'emitter_identity')
        t.BuildCCE(kernel_name=name,inputs=list(ins),outputs=list(outs),config={'save_temp_cce_file':True,'dump_cce_code':False});row['built']=True
    finally: os.chdir(ROOT); row['build_wall_s']=clock()-start
    stem=d/'kernel_meta'/name
    return registered(c,lib,c.read_generated(stem.with_suffix('.o'),2<<20,root=ROOT),c.read_generated(stem.with_suffix('.json'),65536,root=ROOT),name,row)

def rne(np,f):
    need(bool(np.isfinite(f).all()),'nonfinite_reference');u=f.view('<u4');hi=u>>16;lo=u&65535
    return (hi+((lo>32768)|((lo==32768)&(hi%2!=0)))).astype('<u2')

def fixture(m):
    import numpy as np
    rng=np.random.default_rng(362026+m); xs=rng.uniform(.01,.99,m).astype('<f4');xs[::3]*=-1
    ws=rng.uniform(-.03,.03,N).astype('<f4'); xs[:4]=[1.,0.00044052404700778425,-0.,-1.]
    ws[:6]=np.array([0x3f807fff,0x3f808000,0x3f808001,0x3f817fff,0x3f818000,0x3f818001],'<u4').view('<f4')
    ws[6:9]=[0.,-0.,0.0018473740201443434]
    acc=np.empty((N//16,m,16),'<i4'); gold=np.empty((m,N),'<u2');hits=0
    for s in range(0,m,16):
        a=rng.integers(-2147483648,2147483648,(16,N),dtype=np.int32); a[0,:6]=1;a[3,:6]=-1
        a[0,9:15]=[2**24-1,2**24+1,-2**24-1,-2**24+1,2**31-1,-2**31]
        if s==0: a[1,8]=153298
        acc[:,s:s+16,:]=a.reshape(16,N//16,16).transpose(1,0,2);f=a.astype('<f4'); x=xs[s:s+16,None]
        v=np.multiply(np.multiply(f,x,dtype=np.float32),ws[None,:],dtype=np.float32);v+=np.float32(0.)
        gold[s:s+16]=rne(np,v);wrong=f*(x*ws[None,:]);wrong+=np.float32(0.);other=rne(np,wrong)
        if s==0: need(other[1,8]!=gold[1,8],'bad_scale_order_witness')
        hits+=int(np.count_nonzero(other!=gold[s:s+16]))
    return (acc,xs,ws,np.arange(32,dtype=np.int8)),gold,hits

def synthetic(torch,npu,lib,h,sym,stream,m,row):
    import numpy as np
    arrays,gold,hits=fixture(m);pins=[digest(a) for a in arrays];dev=tuple(torch.from_numpy(a).to('npu:0') for a in arrays)
    out=torch.empty((m,N),dtype=torch.int16,device='npu:0');args=(*dev,out);validate_epi(torch,npu,args,m)
    row.update(scale_order_witnesses=hits,words_compared=gold.size,oracle_sha256=digest(gold),input_sha256=pins,launches=[])
    for mark in (0x32af,-0x3a51):
        out.fill_(mark);torch.npu.synchronize();need(bool((host(out)==mark).all()),'sentinel_not_present');start=clock()
        launch(lib,h,sym,stream,args);need(lib.fa910a_sync(stream)==0,'synthetic_sync');elapsed=clock()-start
        got=host(out).view('<u2');diff=int(np.count_nonzero(got!=gold));immutable=[digest(host(t)) for t in dev]==pins
        row['launches'].append(dict(sentinel=mark,launch_sync_s=elapsed,unchanged_all_inputs=immutable,mismatching_words=diff,actual_sha256=digest(got)))
        need(not diff and immutable,'synthetic_mismatch_or_modified_input')

def station(old,t,key,groups,row):
    v=memoryview(host(t)).cast('B'); n=len(v)//groups;need(n>0 and n*groups==len(v),'bad_station_extent')
    hh=[digest(v[i*n:(i+1)*n]) for i in range(groups)];bad=sum(h!=old.GOLD[key] for h in hh)
    row[key]=dict(groups=groups,first_sha256=hh[0],unequal_groups=bad);need(not bad,'station_'+key+'_mismatch')

def profile(torch,audit,ops,gs,es):
    audit.ROOT=ROOT
    info=audit.profile_residency(torch,ops,M)
    p,=(ROOT/('profile-m%d'%M)).glob('**/trace_view.json');raw=p.read_bytes();need(digest(raw)==info['trace_sha256'],'trace_changed');events=json.loads(raw)
    if isinstance(events,dict): events=events['traceEvents']
    ids={e['pid'] for e in events if e.get('name')=='process_name' and e.get('args',{}).get('name')=='Ascend Hardware'}
    hw=[e for e in events if e.get('ph')=='X' and e.get('pid') in ids];names=[e['name'] for e in hw]
    info.update(projection_hits=names.count(gs.decode()),fused_writeback_hits=names.count(es.decode()))
    R['trace']=info
    need(info['verified_memcpy_tasks']==0 and len(hw)==info['device_tasks'] and all(e.get('args',{}).get('Task Type')=='AI_CORE' for e in hw),'non_aicore_or_copy')
    need(info['projection_hits']==2 and info['fused_writeback_hits']==1,'unexpected_profile_symbols')

def real(torch,npu,lib,stack,eh,es,stream,old,c):
    import activation_lane as ai
    import activation910a as act
    import bench_packed_qkv as audit
    import packed_epilogue as ep
    from static_weight_pack import pack_static_weight
    p,rq=old.p,old.rq;R['phase']='real_qkv_operands';start=clock()
    with rq.checked_file(p.WEIGHTS_PATH,p._check_file) as (fd,st):
        header,off,_=rq.read_header(fd,st.st_size,expected_length=p.HEADER_SIZE,expected_sha=p.HEADER_SHA)
        (name,wmeta),(scale,smeta)=rq.locate_qkv(rq.tensor_table(header,off,st.st_size));need((name,scale)==(p.WEIGHT_NAME,p.SCALE_NAME),'wrong_real_input')
        wb,sb=rq.read_range(fd,wmeta),rq.read_range(fd,smeta)
    need(digest(wb)==p.WEIGHT_SHA and digest(sb)==p.SCALE_SHA,'weight_or_scale_pin');wp=pack_static_weight(wb,N,K);del wb
    need(digest(wp)==old.SHA_PACK,'weight_layout_pin');w=torch.frombuffer(wp,dtype=torch.int8).view(N//64,K//32,64,32).to('npu:0');del wp
    ws=torch.frombuffer(bytearray(sb),dtype=torch.float32).to('npu:0'); aux=tuple(torch.full((32,),v,dtype=torch.int8,device='npu:0') for v in (17,-19))
    x16=act.frozen_c02_input().to('npu:0');station(old,x16,'input',1,R.setdefault('fixture',{}));x=x16.repeat(64,1)
    y=torch.empty((N//16,M,16),device='npu:0',dtype=torch.int32);torch.npu.synchronize();R['read_pack_stage_s']=clock()-start
    stem=old.OLD/'build-prod/kernel_meta'/old.NAME;obj=c.read_generated(stem.with_suffix('.o'),2<<20,root=old.OLD);mt=c.read_generated(stem.with_suffix('.json'),65536,root=old.OLD)
    need((digest(obj),digest(mt))==(old.OBJ,old.META),'gemm_pin');gh,gs=stack.enter_context(registered(c,lib,obj,mt,old.NAME,R.setdefault('gemm',{})))
    static=(x,w,*aux,ws);pins=[digest(host(t)) for t in static];need(pins[1]==old.SHA_PACK and pins[-1]==p.SCALE_SHA,'resident_weight_pin')
    def project(fused,proof=None):
        q,s=ai.ck_activation_i8(x);a=q.view(M,K//32,32).transpose(0,1).contiguous();args=(a,w,*aux,y)
        if proof is not None:
            station(old,q,'q',64,proof);station(old,s,'scale',64,proof)
            c.exact_gm_operands(torch,npu,args,((K//32,M,32),(N//64,K//32,64,32),(32,),(32,),(N//16,M,16)));y.fill_(1<<29)
        torch.npu.synchronize();launch(lib,gh,gs,stream,args);need(lib.fa910a_sync(stream)==0,'real_gemm_sync')
        if proof is not None: station(old,y.transpose(0,1).contiguous().view(M,N),'i32',64,proof)
        if fused:
            z=torch.empty((M,N),dtype=torch.int16,device='npu:0'); eargs=(y,s,ws,aux[0],z)
            if proof is not None: validate_epi(torch,npu,eargs,M);z.fill_(-14928)
            launch(lib,eh,es,stream,eargs)
        else:
            z0,cols,_=ep._operands(y,s,ws,'bf16',None);dense=z0.permute(0,2,1,3).contiguous().view(M,N)
            z=ai.word_store(torch,ep._scaled(dense,s[:,None],cols,None,torch.float32))
        torch.npu.synchronize()
        if proof is not None: station(old,z,'bf16',64,proof)
        return z
    proofs=R['real_stations']={}
    for label,fused in [('baseline',False),('candidate',True)]:
        R['phase']='strict_'+label; proofs[label]={};z=project(fused,proofs[label]);del z
    need([digest(host(t)) for t in static]==pins,'real_inputs_changed_before_profile');record('real-exact-before-profile',R)
    R['phase']='profile';profile(torch,audit,(lambda:project(False),lambda:project(True)),gs,es);record('profile-gate',R)
    for label,fused in [('baseline',False),('candidate',True),('restored',False)]:
        R['phase']='timing_'+label;phase=R.setdefault('warm_full_qkv',{})[label]={'samples_ms':[]};z=project(fused);del z
        torch.npu.reset_peak_memory_stats(0);phase.update(allocated_before=torch.npu.memory_allocated(0),reserved_before=torch.npu.memory_reserved(0))
        for _ in range(7):
            torch.npu.synchronize();start=clock();z=project(fused);elapsed=clock()-start;phase['samples_ms'].append(1000*elapsed)
            station(old,z,'bf16',64,phase);del z
        phase.update(median_ms=statistics.median(phase['samples_ms']),peak_allocated=torch.npu.max_memory_allocated(0),peak_reserved=torch.npu.max_memory_reserved(0))
        need([digest(host(t)) for t in static]==pins,'real_inputs_changed_'+label);record('phase-'+label,R)

def work(torch,npu,plat,tik,llvm,lib):
    import run_resident_qkv as old
    import activation_lane as ai
    import bench_packed_qkv as audit
    import run_i8_micro as c
    import packed_epilogue, tik_qkv_epilogue
    for n in SOURCES:
        mod=sys.modules.get(n[:-3]);need(mod is None or Path(mod.__file__).resolve()==ROOT/n,'unexpected_import_origin')
    torch.npu.set_option({'ACL_PRECISION_MODE':'must_keep_origin_dtype'}); torch.set_warn_always(True)
    warnings.filterwarnings('error',message=r'(?is).*(fall.?back|fall back|not.*supported).*CPU.*')
    R['phase']='baseline_rne';orig=audit.word_store
    try: audit.word_store=ai.word_store;R['baseline_rne']=audit.test_store(torch)
    finally: audit.word_store=orig
    stream=ctypes.c_void_p(torch.npu.current_stream().npu_stream);need(bool(stream.value),'no_stream')
    with ExitStack() as stack:
        for m in (16,M):
            row=R['shapes'][str(m)]={};R['phase']='build_m%d'%m;h,sym=stack.enter_context(build(c,lib,tik,plat,m,row));R['phase']='synthetic_m%d'%m
            synthetic(torch,npu,lib,h,sym,stream,m,row);record('synthetic-exact-m%d'%m,R)
        real(torch,npu,lib,stack,h,sym,stream,old,c)

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--one-attempt',action='store_true',required=True);ap.parse_args()
    import run_i8_micro as c
    c.check_private_runtime_root(ROOT,__file__);need(c.read_small(ROOT/'launcher-started',64,private=True)==(RUN_ID+'\n').encode(),'wrong_start_marker')
    record('attempt',{'run_id':RUN_ID,'pid':os.getpid()});signal.signal(signal.SIGTERM,c.stop_on_term);start=clock()
    try:
        R['phase']='fresh_handoff';pins={n:digest(c.read_small(ROOT/n,c.SOURCE_LIMIT,private=True)) for n in SOURCES};gate=json.loads(c.read_small(ROOT/'execution-gate.json',8192,private=True))
        R['admission']=c.checked_handoff(gate,boot_id=c.BOOT.read_text().strip(),now_ns=time.clock_gettime_ns(time.CLOCK_BOOTTIME),source_hashes=pins,scope=SCOPE,run_id=RUN_ID,sources=SOURCES)
        need(gate['start_comment']==START and R['admission']['handoff_age_ns']<=30*c.NS,'wrong_or_stale_handoff')
        need(digest(c.read_small((c.SDK/'set_env.sh').resolve(),c.SOURCE_LIMIT))==gate['cann_env_sha256']==CANN and digest(c.read_small(c.BRIDGE,4<<20))==c.BRIDGE_SHA,'sdk_or_bridge_changed')
        R['sources']=pins;record('admission',R);c.with_checked_runtime(R,c.SDK.resolve(strict=True),work)
        R.update(completed=True,phase='complete_private_projection_only')
    except Exception as exc:
        R.update(error_type=type(exc).__name__,error_code=str(exc) if isinstance(exc,Refusal) else c.native_failure_code(exc)); c.write_new(ROOT/'private-error.txt',traceback.format_exc()[-8000:].encode(errors='replace'))
    R['elapsed_s']=clock()-start;record('receipt',R);return int(not R['completed'])

if __name__=='__main__':sys.exit(main())
