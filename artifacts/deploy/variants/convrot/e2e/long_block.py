"""Memory-bounded *diagnostic* block stack, no launcher or hardware admission.

Tile only row-independent projection, norm, RoPE and MLP work. Assemble one
full FP16 Q/K/V bank each on npu:0, run one genuine masked global TBE FA per
block, then consume its output by row tiles. No windowed/local attention, no
full [M,28672] gate/up tensor, no host projection or implicit CUDA-equivalence
claim. Inputs are expanded BF16 words (FP32 storage), exact C43 interpretation.

Call chain_c43.configure_fa(private_root) in a private, already leased/checked
worker; enter torch.inference_mode() and an initialized layer_staging store.
`with admitted_long(torch,npu,store,authorize=guard,process_limit_bytes=...,
extra_reserve_bytes=...,report=admission) as engine:` runs two block0 prefix
proofs. `engine.run(x,md,report,depth=1)` then `engine.admit_stack(report)`
checks the M1024 C43 50-layer golden before any `engine.run(...,depth=50)`.
No P95, NFE, production token count, allocator peak or numerical acceptance
of larger geometry inferred. D2H only for explicitly requested output proofs.
"""
from __future__ import annotations
from contextlib import contextmanager
import hashlib,json,math,os,threading,time,warnings
from pathlib import Path

if __package__:
    from . import chain_c43 as c, activation_lane as lane
else:
    import chain_c43 as c
    import activation_lane as lane

H,HEADS,D,F,TILE=5376,56,128,14336,1024
GOLD_SHA='a5c0fa8b49d9e118d58bf83e76d1569b0666f62a4b0938d78fd52948e3bc18c5'
OPS=('qkv','out','fc1','fc2')


def need(ok,reason):
    if not ok: raise ValueError(reason)


def geometry(live,padded,*,tile=TILE):
    """Require the supplied SGLang 64-aligned layout; never invent live keys."""
    need(type(live) is int and type(padded) is int and live>0 and padded==((live+63)//64)*64,'expected minimal 64-aligned FL2VA packing')
    need(type(tile) is int and 64<=tile<=TILE and tile%64==0,'row tile must be 64-aligned, <=1024')
    return [(i,min(i+tile,padded)) for i in range(0,padded,tile)]


def local_segments(segments,begin,end):
    """Intersect the *global* valid modality/time map with a local row slab."""
    pts=[];pos=0
    for a,b,t,k in segments:
        lo=max(a,begin)-begin; hi=min(b,end)-begin
        if hi>lo:
            need(lo==pos,'segment gap/overlap in tile');pts.append((lo,hi,t,k));pos=hi
    need(pos==end-begin,'incomplete tile segments');return pts


def workspace_bytes(m,kernel_m):
    # Upper estimate for explicit visible buffers; not compiler scratch or a
    # live HBM reading. The user's separate reserve covers allocator/backend.
    # Three caller FP16 QKV + FA output, FP32 residual and next residual.
    outer=m*(4*(HEADS*D)*2+2*H*4+48*2*4)
    # Kernel's q/k/v/o/isrc + lse; include internal padded QKV, contiguous
    # output copies, and small per-row data even if this shape avoids padding.
    inner=kernel_m*(10*(HEADS*D)*2+HEADS*4)
    # Eager CK intermediates and simultaneous BF16 expansions + norm/gate: bound
    # the local term independently of FULL sequence and avoid dense Sq x Sk.
    local=2<<30
    need(type(m) is int and type(kernel_m) is int and 0<m<=kernel_m and m%16==kernel_m%16==0,'unexpected FA geometry')
    return outer+inner+local


def _proof(torch,x,live):
    # Only transfer at most one tile of words at a time; retain no device
    # tensors between audit tiles. A nonfinite padded query is a real failure.
    h=hashlib.sha256();finite=True
    for b in range(0,x.shape[0],TILE):
        tile=x[b:b+TILE];finite=finite and bool(tile.isfinite().all());take=max(0,min(live-b,tile.shape[0]))
        if take: h.update(lane.word_store(torch,tile[:take].contiguous()).detach().cpu().contiguous().numpy())
    need(finite,'nonfinite activation');return h.hexdigest()


def _update(hs,tag,x,b,live,torch):
    if hs is None:return
    n=max(0,min(live-b,len(x)));need(bool(x.isfinite().all()),'nonfinite '+tag)
    if n: hs[tag].update(lane.word_store(torch,x[:n].contiguous()).detach().cpu().contiguous().numpy())


def _once(torch,layer,x,co,si,tv,segments,live,global_attention,*,tile,collect,poison):
    m=len(x);spans=geometry(live,m,tile=tile);gathers={tag:hashlib.sha256() for tag in c.PINS} if collect else None
    counts=dict.fromkeys(OPS,0)
    def bf(u):return lane._bf16_rne(torch,u.contiguous(),False)
    def aux(name):
        v=layer.aux(name);return c.c39.expanded(torch,v) if v.dtype==torch.int16 else v.float()
    def proj(key,u):
        # A logically contiguous slice may carry a nonzero storage_offset.
        if u.storage_offset()!=0:u=u.clone(memory_format=torch.contiguous_format)
        w=layer.project(key,u.contiguous(),diagnostic=True);counts[key]+=1
        return c.c39.expanded(torch,w)
    def rms(u,w):return bf((u*torch.rsqrt(u.square().mean(-1,keepdim=True)+c.c39.EPS))*w)
    aw,ab=aux('adaln_proj.linear.weight'),aux('adaln_proj.linear.bias'); mod=tv[:,0:1]*aw[:,0].contiguous()[None,:]
    for j in range(1,8):mod.add_(tv[:,j:j+1]*aw[:,j].contiguous()[None,:])
    mod=(mod+ab).view(len(tv),3,6,H);need(bool(mod.isfinite().all()),'nonfinite AdaLN')
    n1,n2,nq,nk=[aux(k) for k in ('norm1.weight','norm2.weight','attn.q_norm.weight','attn.k_norm.weight')]
    def shifted(v,w,ss,sc,seg):
        v=rms(v,w);return bf(torch.cat([v[a:z]*(1.+mod[t,k,sc])+mod[t,k,ss] for a,z,t,k in seg]))
    def gated(v,other,g,seg):return bf(torch.cat([v[a:z]+mod[t,k,g]*other[a:z] for a,z,t,k in seg]))
    def rotate(v,w,bb,ee):
        v=rms(v,w);lo,hi=v[...,:48],v[...,48:96];lhs,rhs=co[bb:ee],si[bb:ee]
        return torch.cat((bf(lo*lhs-hi*rhs),bf(hi*lhs+lo*rhs),v[...,96:]),-1)
    banks=[torch.empty((1,HEADS,m,D),device=x.device,dtype=torch.float16) for _ in range(3)]
    def add_qkv(b,e):
        _update(gathers,'input',x[b:e],b,live,torch)
        h=shifted(x[b:e],n1,0,1,local_segments(segments,b,e));raw=proj('qkv',h).view(e-b,3,HEADS,D)
        for i,v in enumerate((rotate(raw[:,0],nq,b,e),rotate(raw[:,1],nk,b,e),raw[:,2])):
            banks[i][0,:,b:e,:].copy_(v.transpose(0,1).to(torch.float16))
    for b,e in spans:add_qkv(b,e)
    if poison and live<m: banks[1][:,:,live:,:].fill_(7.);banks[2][:,:,live:,:].fill_(-11.)
    # All q/k/v rows are available now. CRITICAL: never move this call into
    # either tile loop; the denominator must cover all and only valid keys.
    torch.npu.synchronize();attn=global_attention(*banks,n_pad=m-live);torch.npu.synchronize();banks.clear()
    need(attn.dtype==torch.float16 and attn.shape==(1,HEADS,m,D) and attn.device==x.device,'bad global attention')
    out=torch.empty_like(x)
    def finish(b,e):
        n=e-b;seg=local_segments(segments,b,e);local=bf(attn[0,:,b:e,:].transpose(0,1).contiguous().reshape(n,HEADS*D).float()); _update(gathers,'attention',local,b,live,torch)
        mid=gated(x[b:e],proj('out',local),2,seg); _update(gathers,'msa_residual',mid,b,live,torch)
        h=shifted(mid,n2,3,4,seg); gate,up=proj('fc1',h).split(F,-1); act=bf(bf(gate/(1.+torch.exp(-gate)))*up)
        _update(gathers,'swiglu_to_fc2',act,b,live,torch); yy=gated(mid,proj('fc2',act),5,seg)
        _update(gathers,'block_output',yy,b,live,torch);out[b:e].copy_(yy)
    for b,e in spans:finish(b,e)
    need(counts==dict.fromkeys(OPS,len(spans)),'missing projection tile');return out,({tag:h.hexdigest() for tag,h in gathers.items()} if gathers is not None else {}),counts


class _Engine:
    def __init__(self,torch,npu,store,guard,limit,reserve,ref):
        import fa910a as fa
        self.t,self.npu,self.store,self.guard,self.limit,self.reserve,self.ref,self.fa=torch,npu,store,guard,limit,reserve,ref,fa
        self.owner=(os.getpid(),threading.get_ident()); self.block_ok=False;self.stack_ok=False; self.closed=False;self.failed=False;self.busy=False
    def _check(self):
        need((os.getpid(),threading.get_ident())==self.owner and not self.closed and not self.failed,'closed, failed, or shared engine');c.ls._authorize(self.guard)
    def _run(self,x,md,r,depth,tile,verify,poison=False,expected=None):
        self._check(); t=self.t;c.ls.bp._runtime_guard(t);need(t.is_inference_mode_enabled() and type(depth) is int and depth in (1,50) and not self.busy,'unadmitted runtime/depth or nested call');self.busy=True
        try:
            need(x.device==t.device('npu:0') and x.dtype==t.float32 and x.ndim==2 and x.shape[1]==H and x.is_contiguous(),'bad hidden stream')
            need(type(md) is dict and set(md)=={'live','segments','times','position_ids'},'bad metadata keys');live,seg,times,pos=(md[k] for k in ('live','segments','times','position_ids'));m=len(x);spans=geometry(live,m,tile=tile)
            c.validate_layout(m,live,times,seg);need(pos.device==x.device and tuple(pos.shape)==(m,3) and pos.dtype==t.float32 and bool(pos.isfinite().all()),'bad positions')
            k=self.fa._kernel_sequence_length(m,D,enabled=self.fa._USE_TILE_PADDING);bytes_=workspace_bytes(m,k)
            r.update(m=m,live=live,valid_keys=live,pad_keys=m-live,kernel_rows=k,row_tile=tile,ntiles=len(spans),depth=depth,extra_workspace_est_bytes=bytes_,warm_clip_claim=False,production_accepted=False,global_attention_calls=0,projection_tile_calls=dict.fromkeys(OPS,0),layers=[])
            r['memory_admission']=c.ls._memory(t,bytes_,self.reserve,self.limit)
            for b,e in spans:
                u=x[b:e];need(bool(u.isfinite().all()) and t.equal(u,lane._bf16_rne(t,u.contiguous(),False)),'hidden not finite expanded BF16')
            table=self.store.global_aux('adaln_t_table'); inv=self.store.global_aux('rope.inv_freq'); ang=(pos[:,:,None]*inv).reshape(m,48)
            co=lane._bf16_rne(t,ang.cos().contiguous(),False)[:,None,:];si=lane._bf16_rne(t,ang.sin().contiguous(),False)[:,None,:]
            rows=[]
            for tm in times:
                v=t.tensor(tm,device=x.device,dtype=t.float32)*1024.;i=min(math.floor(tm*1024),1023);rows.append(t.lerp(table[i],table[i+1],v-i))
            tv=t.stack(rows); prev=_proof(t,x,live) if verify else None
            for i in range(depth):
                self._check(); start=time.perf_counter()
                with self.store.layer(i) as layer:y,stations,counts=_once(t,layer,x,co,si,tv,seg,live,self.fa.flash_attention_910a,tile=tile,collect=(i==0 and verify),poison=poison)
                r['global_attention_calls']+=1
                # Re-read real device/allocator state for this process; static
                # workspace arithmetic alone does not establish an HBM peak.
                mem=c.ls._memory(t,0,self.reserve,self.limit)
                r['highest_reserved_observed']=max(r.get('highest_reserved_observed',0),mem['reserved'])
                r['lowest_free_observed']=min(r.get('lowest_free_observed',mem['free']),mem['free'])
                for key,returned in counts.items():r['projection_tile_calls'][key]+=returned
                row={'index':i,'audited':verify};r['layers'].append(row)
                if verify:
                    h=_proof(t,y,live);need(prev!=h,'unchanged residual');row.update(live_output_sha256=h,previous_live_sha256=prev);prev=h
                    if i==0:r['first_stations']=stations;need(stations['block_output']==h,'tiled output digest disagrees with dense output digest')
                    if expected is not None:need(h==expected[i],f'C43 digest mismatch layer {i}')
                x=y;row['wall_with_requested_audits_s']=time.perf_counter()-start
            return x
        except BaseException:self.failed=True;raise
        finally:self.busy=False
    def admit_stack(self,report):
        self._check();need(self.block_ok and not self.stack_ok,'bad 50-layer admission transition')
        x,md=c.c39_fixture(self.t);self._run(x,md,report,50,TILE,True,expected=self.ref)
        need(report['first_stations']==c.PINS,'C39 five-station drift');self.stack_ok=True
    def run(self,hidden,metadata,report,*,depth,verify=False):
        need(self.block_ok and type(depth) is int and depth in (1,50) and (depth==1 or self.stack_ok) and type(verify) is bool,'run not admitted')
        return self._run(hidden,metadata,report,depth,TILE,verify)


@contextmanager
def admitted_long(torch,npu,store,*,authorize,process_limit_bytes,extra_reserve_bytes,report,reference_receipt_path=None):
    """Require a live caller guard and caller-owned C43-configured FA + store.
    First prove all C39 block0 stations using 1 full tile and 2 half tiles with
    poisoned masked tail; then permit longer input block0. `admit_stack` checks
    every C43 layer output with one global FA per block before depth=50 is usable.
    """
    c.ls._authorize(authorize);c.ls.bp._runtime_guard(torch);need(torch.is_inference_mode_enabled(),'requires inference mode');common=c.common
    path=Path(reference_receipt_path) if reference_receipt_path is not None else c.ROOT/'receipt.json'
    need(path==c.ROOT/'receipt.json' and common.private_dir(c.ROOT),'C43 original receipt required');raw=common.read_generated(path,131072,root=c.ROOT);need(common.digest(raw)==GOLD_SHA,'C43 receipt hash')
    ref=json.loads(raw);need(ref['completed'] is True and ref['first_stations']==c.PINS and ref['staging']['full_sha256']==c.ls.bp.FULL_SHA and ref['final_live_words_sha256']==ref['layers'][-1]['output_live_words_sha256'],'C43 reference invalid')
    engine=_Engine(torch,npu,store,authorize,process_limit_bytes,extra_reserve_bytes,[r['output_live_words_sha256'] for r in ref['layers']]);need(len(engine.ref)==50,'incomplete C43')
    try:
        with warnings.catch_warnings():
            warnings.filterwarnings('error',message=r'(?is).*(fall\s*back|fallback|not.*supported).*CPU.*');x,md=c.c39_fixture(torch)
            for tag,tile,poison in [('one_tile',1024,False),('two_tiles_tail_poison',512,True)]:
                rr=report[tag]={}; out=engine._run(x,md,rr,1,tile,True,poison=poison,expected=engine.ref);need(rr['first_stations']==c.PINS,tag+' C39 station mismatch');del out
            engine.block_ok=True; yield engine
    finally:engine.closed=True
