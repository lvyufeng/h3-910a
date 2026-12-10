"""C57: bounded wall-clock attribution of one warm, dense C51/C55 M12992 block 0.
No profiler, new kernels, patched modules, host weight cache or measured clip latency.
Only the middle leg brackets tensor projection and global attention calls with extra
synchronizations. Its partition describes *that leg*. The outer legs measure the
perturbation; membership in a named span is not a hardware-kernel latency claim.
"""
from __future__ import annotations
import argparse,ctypes,json,os,signal,statistics,sys,time,traceback,warnings
from pathlib import Path
if __package__:
    from . import c55_qkv as prev
else:
    import c55_qkv as prev
c,lb,ref=prev.c,prev.lb,prev.ref
RUN='e2e20261210c57';ROOT=Path('/home/h3-convrot-i8-'+RUN)
C55_RECEIPT='36f2761fbbe9f924ba5dd2a17dd8e294ca97957ccfcc55a13f0ee2391ca0c45e'
ROWS=(1024,)*12+(704,);OPS=('qkv','out','fc1','fc2','global_fa');SAMPLES=3

def need(ok,msg):
    if not ok:raise ValueError(msg)

def save(name,r):
    b=(json.dumps(r,sort_keys=True,allow_nan=False,indent=2)+'\n').encode();need(len(b)<128*1024,'oversize receipt');c.write_new(ROOT/(name+'.json'),b)

def golds(raw,raw51):
    need(c.digest(raw)==C55_RECEIPT,'C55 receipt identity');r=json.loads(raw);gold=prev.check_gold(raw51);d=r['admission']['dense'];words=d['output_words']
    need(r['completed'] is True and r['run_id']==prev.RUN and r['fixture_seed']==ref.SEED and r['c51_block0_sha256']==prev.C51_BLOCK and d['stations']==gold and d['poison_live_sha256']==words['live_sha256']==gold['block_output'] and len(words['all_sha256'])==64 and r['dense_dispatch_restored'] is True,'historical admission failed')
    need(r['admission']['fused']==r['admission']['restored']==d and [q['rows'] for q in d['qkv_tile_hashes']]==list(ROWS),'inconsistent C55 reference');ref.check_plan(r['packing']);return gold,words,r

def prepare_fa(fa):
    # Same C55 artifacts and exact key; copying into an empty, private cache before
    # the first FA call rules out a cache miss. Do not change historical globals.
    n=fa._kernel_sequence_length(12992,128,enabled=fa._USE_TILE_PADDING);key=fa._kernel_cache_key(1,56,n,128,fa.pick_tile(n,128),fa.pick_tile(n,304),fa._runtime_core_budget(),12990)
    need(key==prev.FA_NAME and Path(fa._KERNEL_DIR)==ROOT/'fa_cache' and not fa._CACHE,'wrong FA configuration');src=prev.ROOT/'fa_cache'/key;dest=ROOT/'fa_cache'/key;dest.mkdir(parents=True,mode=0o700,exist_ok=False)
    for ext,sha in prev.FA_PINS.items():
        name=key+'.'+ext;b=c.read_generated(src/name,8<<20,root=prev.ROOT);need(c.digest(b)==sha,'verified FA changed');c.write_new(dest/name,b)
    return key

class Brackets:
    def __init__(self,sync,clock=time.perf_counter_ns):self.sync=sync;self.clock=clock;self.records=[];self.inside=False
    def call(self,key,rows,fn,*args,**kwargs):
        need(key in OPS and not self.inside and len(self.records)<53,'nested/too many spans');self.inside=True
        try:
            pre=self.clock();self.sync();start=self.clock();y=fn(*args,**kwargs);self.sync();end=self.clock()
            self.records.append((key,rows,pre,start,end));return y
        finally:self.inside=False

def partition(t0,t1,records):
    """Only nonoverlapping [start,end) counted as named ops. Gaps include pre-sync.
    Exact partition uses perf_counter_ns integers; optional gap decomposition must
    never be mistaken for individual norm/position/activation kernel durations.
    """
    need(type(t0) is type(t1) is int and t1>t0 and len(records)==53,'incomplete block spans')
    expected=[('qkv',m) for m in ROWS]+[('global_fa',12992)]+[(key,m) for m in ROWS for key in ('out','fc1','fc2')]
    need([(a,b) for a,b,*_ in records]==expected,'wrong call order/geometry')
    named={k:0 for k in OPS};gap={k:0 for k in OPS};pre_total=0;cursor=t0;intervals=[]
    for key,rows,pre,start,end in records:
        need(cursor<=pre<=start<end<=t1,'overlap or invalid duration');delta=end-start;named[key]+=delta;gap[key]+=start-cursor;pre_total+=start-pre;cursor=end
        intervals.append([key,rows,start-t0,end-start,start-pre])
    end_gap=t1-cursor;remainder=sum(gap.values())+end_gap;total=t1-t0
    need(sum(named.values())+remainder==total and pre_total<=remainder,'time partition mismatch')
    return dict(block_wall_ns=total,calls={k:sum(key==k for key,*_ in records) for k in OPS},named_ns=named,unattributed_remainder_ns=remainder,remainder_before_next_named_op_ns=gap,remainder_after_last_op_ns=end_gap,extra_pre_sync_ns_within_remainder=pre_total,named_plus_remainder_ns=total,intervals=intervals)

class Layer:
    def __init__(self,borrow,br):self.aux=borrow.aux;self.project_=borrow.project;self.br=br
    def project(self,key,x,*,diagnostic=False):return self.br.call(key,len(x),self.project_,key,x,diagnostic=diagnostic)

def summarize(legs):
    a,b,z=(legs[k]['calls'] for k in ('control','instrumented','restore'));need(len(a)==len(b)==len(z)==SAMPLES,'incomplete legs');med=statistics.median
    walls=[med(row['block_wall_ns'] for row in rows) for rows in (a,b,z)];need(min(walls)>0,'bad median')
    # Use median-total *representative call* for an additive breakdown rather
    # than adding per-segment medians from different calls. All raw calls retained.
    rep=min(range(len(b)),key=lambda i:abs(b[i]['block_wall_ns']-walls[1]));r=b[rep];ns={**r['named_ns'],'unattributed_remainder':r['unattributed_remainder_ns']};need(sum(ns.values())==r['block_wall_ns'],'bad median call sum')
    return dict(leg_medians_s=dict(zip(('control','instrumented','restore'),[v*1e-9 for v in walls])),instrumented_vs_control_wall_ratio=walls[1]/walls[0],instrumented_vs_restore_wall_ratio=walls[1]/walls[2],representative_instrumented_call=rep,breakdown_ms={k:v/1e6 for k,v in ns.items()},share_of_that_call={k:v/r['block_wall_ns'] for k,v in ns.items()},largest_interval_class=max(ns,key=ns.get),largest_named_span_class=max(r['named_ns'],key=r['named_ns'].get))

def measure(t,npu,lib,auth,r):
    import conditioning as con
    need(auth(),'expired');t.npu.set_option({'ACL_PRECISION_MODE':'must_keep_origin_dtype'});fa=ref.c43.configure_fa(ROOT);gold,words,historical=golds(c.read_generated(prev.ROOT/'receipt.json',131072,root=prev.ROOT),c.read_generated(ref.ROOT/'03-full-block0.json',131072,root=ref.ROOT));r['phase']='fixture';kw,tags,proof=con.prepare_c31_text(authorize=auth);p=ref.pf.prepare(t,kw['input_ids'],tags,proof);del kw,tags;r['packing']=p.receipt();ref.check_plan(r['packing']);r['fa']=dict(key=prepare_fa(fa),sha256=prev.FA_PINS);r['c55_receipt_sha']=C55_RECEIPT;r['c51_block0_sha']=prev.C51_BLOCK
    r['phase']='open_store';start=time.perf_counter();ng=t.npu
    with warnings.catch_warnings(),t.inference_mode(),ref.c43.ls.open_store(t,npu,lib,authorize=auth,workspace_reserve_bytes=ref.RESERVE,process_limit_bytes=ref.LIMIT,verify_upload=False) as st:
        warnings.filterwarnings('error',message=r'(?is).*(fall\s*back|fallback|not.*supported).*CPU.*');r['store_open_s']=time.perf_counter()-start;io=ref._head(st,t,auth);h,md,clocks=prev.fixture(t,p,io);del io;co,si,tv,seg,live=prev.prepare_inputs(t,st,h,md);m=len(h);r['fixture_seed']=ref.SEED;r['model_times']=md['times'];r['head_role_times']=clocks
        need(tuple(md['times'])==tuple(historical['model_times']) and tuple(clocks)==tuple(historical['head_role_times']) and st.stats['fills']==[1]*10+[0]*40,'different model clocks or store');r['memory_admission']=ref.c43.ls._memory(t,lb.workspace_bytes(m,m),ref.RESERVE,ref.LIMIT);fills=st.stats['fills'][:];h2d=st.stats['h2d_bytes']
        def run(br,*,verify=False,poison=False):
            count=0
            def att(q,k,v,n_pad):
                nonlocal count
                need(count==0 and n_pad==2 and tuple(q.shape)==tuple(k.shape)==tuple(v.shape)==(1,56,12992,128),'wrong global mask');count+=1
                if br is None:return fa.flash_attention_910a(q,k,v,n_pad=n_pad)
                return br.call('global_fa',m,fa.flash_attention_910a,q,k,v,n_pad=n_pad)
            with st.layer(0) as b:y,sts,ncalls=lb._once(t,b if br is None else Layer(b,br),h,co,si,tv,seg,live,att,tile=lb.TILE,collect=verify,poison=poison)
            need(count==1 and ncalls==dict.fromkeys(lb.OPS,13),'incomplete real projection/mask coverage');return y,sts
        def verify_y(y):
            got={'live_sha256':lb._proof(t,y,live),'all_sha256':lb._proof(t,y,m)};need(got==words,'real output words changed');return got
        r['phase']='admission';y,sts=run(None,verify=True);need(sts==gold,'five C51 stations mismatch');r['admission']=dict(stations=sts,output_words=verify_y(y));del y;bad,_=run(None,poison=True);r['admission']['tail_poison_live']=lb._proof(t,bad,live);del bad;need(r['admission']['tail_poison_live']==words['live_sha256'],'global K/V mask');save('01-admission',r['admission'])
        legs=r['legs']={}
        for key in ('control','instrumented','restore'):
            r['phase']=key;on=key=='instrumented';need(auth(),'expired before leg');warm=Brackets(ng.synchronize) if on else None;start=time.perf_counter();y,_=run(warm);ng.synchronize();wtime=time.perf_counter()-start;verify_y(y);del y;ng.reset_peak_memory_stats(0)
            row=legs[key]={'warmup_s':wtime,'calls':[],'extra_brackets':on}
            for _ in range(SAMPLES):
                need(auth(),'expired before call');br=Brackets(ng.synchronize) if on else None;ng.synchronize();t0=time.perf_counter_ns();y,_=run(br);ng.synchronize();t1=time.perf_counter_ns()
                sample=dict(block_wall_ns=t1-t0) if br is None else partition(t0,t1,br.records);sample['output_words']=verify_y(y);del y;row['calls'].append(sample)
            row.update(median_block_s=statistics.median(a['block_wall_ns'] for a in row['calls'])*1e-9,peak_allocated=ng.max_memory_allocated(0),peak_reserved=ng.max_memory_reserved(0));need(row['peak_reserved']<=ref.LIMIT and st.stats['h2d_bytes']==h2d and st.stats['fills']==fills,'memory limit or resident-store drift');save('leg-'+key,row)
        r['summary']=summarize(legs);r['staging']=st.stats;need(auth(),'expired at exit')
    r.update(completed=True,phase='complete_warm_block0_only')

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--diagnostic',action='store_true',required=True);ap.parse_args();c.check_private_runtime_root(ROOT,__file__);need(c.read_small(ROOT/'launcher-started',64,private=True)==(RUN+'\n').encode(),'wrong marker');c.write_new(ROOT/'attempt.json',json.dumps({'run_id':RUN,'pid':os.getpid()}).encode());signal.signal(signal.SIGTERM,c.stop_on_term)
    r=dict(run_id=RUN,completed=False,phase='gate',scope='one resident block0, C51 primary positive geometry and synthetic post-refiner/media rows; no CUDA/AV/stack throughput',method='perf_counter_ns; added pre/post NPU fences only for 53 middle-leg nonoverlapping intervals. Named spans include all work inside the actual project/FA call, incl original syncs and Python submission; remainder incl RMS/RoPE/AdaLN/MLP activation, bank movement, new pre-fence work, lease/borrow & allocation. No device event times or pure GEMM latency inferred.',interval_columns=['op','rows','start_offset_ns','span_ns','extra_wait_before_span_ns'],measured_kernel_task_counts=False,new_kernel_build=False);start=time.perf_counter()
    try:
        from round43_guard import verified
        auth=verified(ROOT,'c57');need(auth(),'no fresh C57 gate');so=c.RUNTIME/'site/sentencepiece.libs/libgomp-dcaa4144.so.1.0.0';need(c.digest(c.read_small(so,4<<20))==ref.OMP,'OMP pin');_omp=ctypes.CDLL(str(so),mode=ctypes.RTLD_GLOBAL);sys.path.insert(1,str(c.RUNTIME/'omni'));c.with_checked_runtime(r,c.SDK.resolve(strict=True),lambda t,n,p,k,l,lib:measure(t,n,lib,auth,r))
    except Exception as e:r.update(completed=False,error_type=type(e).__name__,error=str(e)[:550]);c.write_new(ROOT/'private-error.txt',traceback.format_exc()[-8000:].encode())
    r['attempt_s']=time.perf_counter()-start;save('receipt',r);return int(not r['completed'])

if __name__=='__main__':raise SystemExit(main())
