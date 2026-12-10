"""Bounded single-worker layer staging for the pinned 50-block ConvRot checkpoint.

This is a library, NOT a launcher. Import and layout inspection do not open the
checkpoint, import torch or touch any device. A fresh, named, leased target run
must verify its own authorization and call open_store *inside* its checked
single-card runtime. The callback is the caller's live gate, not authorization
conferred by this module. No environment changes, kernel builds, model forward,
CPU GEMM/quantization, persistent disk cache or claim of end-to-end equivalence.

Exactly 10 device slots hold blocks 0..9 for the store lifetime. A single
preallocated slot receives blocks 10..49, overwriting in place only between
borrows, after a device fence. CPU reads/packs one weight at a time. This first
implementation does not cache 15+ GB of packed weights in host memory; a cold
transient visit incurs host read + byte permutation + H2D, reported separately.
Only two global curves are staged; this does not stage the whole inference chain.
"""
from __future__ import annotations

from contextlib import contextmanager, ExitStack
from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import threading
import time

if __package__:
    from . import block_projections as bp
else:
    import block_projections as bp

BLOCKS, PERMANENT, TRANSIENT = 50, 10, 10
FILE_BLOCK_BYTES = 387359520
SIZES = {'I8':1, 'U8':1, 'F16':2, 'BF16':2, 'F32':4}
AUX = {'norm1.weight':('BF16',(5376,)), 'norm2.weight':('BF16',(5376,)),
       'attn.q_norm.weight':('BF16',(128,)), 'attn.k_norm.weight':('BF16',(128,)),
       'adaln_proj.linear.bias':('F16',(96768,)), 'adaln_proj.linear.weight':('F16',(96768,8))}
GLOBALS = {'adaln_t_table':('F32',(1025,8),'ac8727cdec52137c73878d004de5bd2a0e19227e8311e29ab3b68f328310e34e'),
           'rope.inv_freq':('F32',(16,),'9cc63b858a37a16bf14e559754d6fee5f50ae74aabfce29fec9097b70902849c')}
DEVICE_SLOT_BYTES = FILE_BLOCK_BYTES - 4*72
FIXED_BYTES = sum(SIZES[d]*math.prod(shape) for d,shape,_ in GLOBALS.values()) + 64
STORE_PAYLOAD_BYTES = (PERMANENT + 1)*DEVICE_SLOT_BYTES + FIXED_BYTES


def need(ok, msg):
    if not ok: raise ValueError(msg)


def _expected():
    result = dict(AUX)
    for s in bp.SPECS.values():
        result.update({s.layer+'.weight':('I8',(s.n,s.k)), s.layer+'.weight_scale':('F32',(s.n,1)),
                       s.layer+'.comfy_quant':('U8',(72,))})
    return result


@dataclass(frozen=True)
class Span:
    dtype: str
    shape: tuple
    begin: int
    end: int

    @property
    def size(self): return self.end-self.begin


def _span(meta, dtype, shape):
    begin,end = meta['begin'],meta['end']
    need(type(begin) is int and type(end) is int and 8+bp.pins.HEADER_SIZE<=begin<end<=bp.pins.FILE_SIZE,
         'invalid absolute payload interval')
    need((meta['dtype'],tuple(meta['shape']))==(dtype,shape) and end-begin==math.prod(shape)*SIZES[dtype],
         'unexpected tensor dtype/shape/extent')
    return Span(dtype,shape,begin,end)


def layout(table):
    """Validate actual metadata for all blocks; no assumption of contiguous layer payloads.

    ``table`` must be from bp.rq.tensor_table, which validates duplicates, offsets,
    sizes and full-file coverage. Recheck our exact subset and global geometry.
    """
    template=_expected(); layers=[]; names=set(); spans=[]
    for i in range(BLOCKS):
        prefix=f'blocks.{i}.'; row={}
        for suffix,(dtype,shape) in template.items():
            name=prefix+suffix; need(name in table, 'missing '+name); names.add(name)
            row[suffix]=_span(table[name],dtype,shape); spans.append(row[suffix])
        need(sum(v.size for v in row.values())==FILE_BLOCK_BYTES, 'block payload total'); layers.append(row)
    need({s for s in table if s.startswith('blocks.')}==names,'unexpected block tensors')
    globals_={name:_span(table[name],dtype,shape) for name,(dtype,shape,_) in GLOBALS.items()}
    spans.extend(globals_.values()); spans.sort(key=lambda s:s.begin)
    need(all(l.end<=r.begin for l,r in zip(spans,spans[1:])), 'overlapping selected byte ranges')
    return layers,globals_


def read_span(fd, span):
    """Binary-only copying. A single mutable host buffer, filled without a second full copy."""
    buf=bytearray(span.size); pos=0
    with memoryview(buf) as view:
        while pos<len(view):
            got=os.preadv(fd,[view[pos:pos+(4<<20)]],span.begin+pos)
            need(got>0, 'short checkpoint read'); pos+=got
    return buf


def parse_marker(raw):
    # Exact SHA fixes all UTF-8 fields and values including the selected group.
    need(len(raw)==72 and bp.digest(raw)==bp.MARKER_SHA,'unknown ConvRot marker')
    obj=json.loads(raw); need(isinstance(obj,dict) and obj,'marker is not a JSON object'); return obj


def _authorize(guard):
    need(callable(guard) and guard() is True, 'caller must verify a fresh named lease for this operation')


def _memory_decision(free,total,allocated,reserved,extra,reserve_bytes,process_limit):
    """Conservative: no credit for allocator cached bytes. Device capacity is measured, not 16/32GB assumed."""
    need(all(type(x) is int for x in (free,total,allocated,reserved,extra,reserve_bytes,process_limit))
         and 0<=free<=total and 0<=allocated<=reserved<=total and extra>=0 and 0<reserve_bytes<=process_limit<=total,
         'invalid or unavailable device memory/limit')
    need(extra+reserve_bytes<=free and reserved+extra+reserve_bytes<=process_limit,
         'insufficient measured free HBM or process headroom')


def _memory(torch,extra,reserve_bytes,process_limit):
    free,total=torch.npu.mem_get_info(0); allocated=torch.npu.memory_allocated(0); reserved=torch.npu.memory_reserved(0)
    _memory_decision(free,total,allocated,reserved,extra,reserve_bytes,process_limit)
    return {'free':free,'total':total,'allocated':allocated,'reserved':reserved}


def _pointer_ok(tensor,npu,shape,dtype):
    need(tensor.device.type=='npu' and tensor.device.index==0 and tensor.dtype==dtype and
         tuple(tensor.shape)==shape and tensor.is_contiguous() and tensor.storage_offset()==0 and
         tensor.data_ptr()>0 and tensor.data_ptr()%32==0 and npu.get_npu_format(tensor) in (0,2),
         'destination not aligned, resident plain GM')


def _torch_dtype(t,d): return {'BF16':t.int16,'F16':t.float16,'F32':t.float32,'I8':t.int8}[d]


def _gm_shape(name,span):
    if span.dtype=='I8':
        n,k=span.shape; return (n//64,k//32,64,32)
    return span.shape


def _verify_transfer(tensor,expected):
    """Untimed, opt-in; return only a digest, no tensor/weight archive."""
    raw=tensor.view(-1); h=hashlib.sha256(); chunk=(2<<20)//raw.element_size()
    for begin in range(0,len(raw),chunk):
        h.update(raw[begin:begin+chunk].detach().cpu().contiguous().numpy())
    need(h.hexdigest()==expected,'device slot byte mismatch')


class _TenPlusOne:
    """Borrow state machine; failed/partially written slots are never published."""
    def __init__(self):
        self.contents=[None]*(PERMANENT+1); self.active=None; self.serial=0; self.failed=False; self.closed=False

    def take(self,index,fill):
        need(type(index) is int and 0<=index<BLOCKS and self.active is None and not self.failed and not self.closed,
             'invalid, nested or unavailable layer borrow')
        slot=index if index<PERMANENT else TRANSIENT
        if self.contents[slot]!=index:
            self.contents[slot]=None
            try: fill(slot,index)
            except BaseException:
                self.failed=True; raise
            self.contents[slot]=index
        self.serial+=1; self.active=(slot,index,self.serial); return self.active

    def valid(self,token):
        need(not self.closed and not self.failed and self.active is not None and self.active==token,'stale layer borrow')

    def give(self,token):
        self.valid(token); self.active=None


class _FencedBridge:
    """Torch can enqueue asynchronously; fence before a raw pointer is consumed."""
    def __init__(self,torch,lib): self.torch,self.lib=torch,lib
    def fa910a_launch(self,*args):
        self.torch.npu.synchronize(); return self.lib.fa910a_launch(*args)
    def fa910a_sync(self,*args): return self.lib.fa910a_sync(*args)


def _register_once(stack,lib):
    from os import fsencode
    regs={}
    for key,s in bp.SPECS.items():
        old=Path('/home/h3-convrot-i8-i8prod20261208c03'+s.suffix); base=old/'build-prod/kernel_meta'/s.stem
        obj=bp.common.read_generated(base.with_suffix('.o'),2<<20,root=old)
        meta=bp.common.read_generated(base.with_suffix('.json'),65536,root=old)
        need((bp.digest(obj),bp.digest(meta))==(s.obj_sha,s.meta_sha),'retained kernel identity')
        sym=bp.common.exact_kernel_metadata(obj,json.loads(meta),s.stem,block_dim=s.blocks).encode('ascii')
        _,path=stack.enter_context(bp.common.sealed_kernel_object(obj)); h=lib.fa910a_register(fsencode(path),sym)
        need(bool(h),'failed sealed kernel registration'); regs[key]=(h,sym)
    return regs


class _Borrow:
    def __init__(self,store,token): self._store,self._token=store,token
    def _slot(self):
        st=self._store; st._thread_guard(); st._plan.valid(self._token); return st._slots[self._token[0]]
    def aux(self,key):
        """Independent on-device copy in saved dtype. BF16 returns INT16 storage words.

        Cloning only small auxiliaries prevents stale aliases to the reusable slot.
        Caller owns any derived/expanded auxiliary buffers and their memory budget.
        """
        need(key in AUX,'unknown layer auxiliary'); return self._slot()[key].clone()
    def project(self,key,x,*,diagnostic=False,stations=False):
        slot=self._slot(); st=self._store; s=bp.SPECS[key]; h,symbol=st._regs[key]
        p=bp.ResidentProjection(st._torch,st._npu,st._fenced,s,h,symbol,slot[s.layer+'.weight'],
                                slot[s.layer+'.weight_scale'],st._aux)
        return p(x,diagnostic=diagnostic,stations=stations)


class _Store:
    def __init__(self,t,npu,lib,ck,layers,globals_,regs,authorize,workspace,limit,verify):
        self._torch,self._npu=t,npu; self._fenced=_FencedBridge(t,lib); self._fd=ck[0]
        self._layers,self._global_spans=layers,globals_; self._stamp=bp.rq._file_stamp(os.fstat(self._fd))
        self._authorize,self._workspace,self._limit,self._verify=authorize,workspace,limit,verify
        self._plan=_TenPlusOne(); self._slots=[]; self._globals={}; self._regs=regs; self._aux=()
        self._owner=(os.getpid(),threading.get_ident()); self.stats=dict(full_sha256=bp.FULL_SHA,header_sha256=bp.pins.HEADER_SHA,
             source_inode=os.fstat(self._fd).st_ino,slot_payload_bytes=DEVICE_SLOT_BYTES,planned_hbm_payload_bytes=STORE_PAYLOAD_BYTES,
             workspace_reserve_bytes=workspace,process_limit_bytes=limit,registrations=len(regs),h2d_bytes=0,d2h_audit_bytes=0,
             layout_read_pack_s=0.,h2d_submit_sync_s=0.,audit_s=0.,fills=[0]*BLOCKS,marker_count=0,
             note='staging only, no default host packed cache, excludes other model components; memory snapshots are not clip peaks')

    def _thread_guard(self):
        need((os.getpid(),threading.get_ident())==self._owner,'single-thread, single-process store')
    def _identity(self):
        need(bp.rq._file_stamp(os.fstat(self._fd))==self._stamp,'open checkpoint identity changed')
    def _budget(self,extra=0):
        snapshot=_memory(self._torch,extra,self._workspace,self._limit)
        self.stats['last_memory']=snapshot
        self.stats['lowest_free']=min(self.stats.get('lowest_free',snapshot['free']),snapshot['free'])
        return snapshot
    def _allocate(self,name,span):
        dtype=_torch_dtype(self._torch,span.dtype); shape=_gm_shape(name,span)
        # Allocate as a plain one-dimensional tensor then view physically: avoid a
        # backend's default 4D NZ reshaping silently consuming extra/stale blocks.
        dst=self._torch.empty(math.prod(shape),device='npu:0',dtype=dtype).view(shape)
        _pointer_ok(dst,self._npu,shape,dtype); return dst
    def _put(self,dst,src):
        t=self._torch; begin=time.perf_counter()
        host=t.frombuffer(src,dtype=dst.dtype).view(dst.shape)
        need(host.device.type=='cpu' and host.numel()*host.element_size()==len(src),'bad host byte view')
        dst.copy_(host,non_blocking=False); t.npu.synchronize()
        self.stats['h2d_submit_sync_s']+=time.perf_counter()-begin; self.stats['h2d_bytes']+=len(src)
        if self._verify:
            begin=time.perf_counter(); _verify_transfer(dst,bp.digest(src)); self.stats['audit_s']+=time.perf_counter()-begin
            self.stats['d2h_audit_bytes']+=len(src)

    def _fill(self,slot,index):
        self._thread_guard(); _authorize(self._authorize); self._identity(); self._budget(); self._torch.npu.synchronize()
        for name,span in self._layers[index].items():
            if span.dtype=='U8': continue  # all 200 markers admitted in initialize, never staged as matrix data
            begin=time.perf_counter(); buf=read_span(self._fd,span)
            if span.dtype=='I8':
                buf=bp.pack_static_weight(buf,*span.shape)
            self.stats['layout_read_pack_s']+=time.perf_counter()-begin
            self._put(self._slots[slot][name],buf); del buf
        self._identity(); self._budget(); self.stats['fills'][index]+=1

    def initialize(self):
        self.stats['memory_before_slots']=self._budget(STORE_PAYLOAD_BYTES)
        for layer in self._layers:
            for span in layer.values():
                if span.dtype=='U8':
                    marker=parse_marker(read_span(self._fd,span)); self.stats['marker_count']+=1
                    if 'serialized_marker' not in self.stats: self.stats['serialized_marker']=marker
                    need(marker==self.stats['serialized_marker'],'projection marker mismatch')
        self._identity(); self._aux=tuple(self._torch.full((32,),v,dtype=self._torch.int8,device='npu:0') for v in (17,-19))
        for name,span in self._global_spans.items():
            buf=read_span(self._fd,span); need(bp.digest(buf)==GLOBALS[name][2],'global auxiliary identity')
            dst=self._allocate(name,span); self._put(dst,buf); self._globals[name]=dst
        for slot in range(PERMANENT+1):
            _authorize(self._authorize); self._budget(DEVICE_SLOT_BYTES)
            self._slots.append({name:self._allocate(name,span) for name,span in self._layers[0].items() if span.dtype!='U8'})
            if slot<PERMANENT:
                token=self._plan.take(slot,self._fill); self._plan.give(token)
        need(self._plan.contents==list(range(PERMANENT))+[None], 'unexpected initialization coverage')
        self.stats['memory_after_slots']=self._budget(); return self

    @contextmanager
    def layer(self,index):
        self._thread_guard(); _authorize(self._authorize)
        need(not self._plan.closed and not self._plan.failed,'closed or failed store')
        self._identity(); self._budget()
        token=self._plan.take(index,self._fill)
        try: yield _Borrow(self,token)
        except BaseException:
            self._plan.failed=True; raise
        finally:
            try: self._torch.npu.synchronize()
            except BaseException: self._plan.failed=True; raise
            finally: self._plan.active=None

    def global_aux(self,name):
        self._thread_guard(); need(not self._plan.closed and not self._plan.failed,'closed or failed store')
        return self._globals[name].clone()

    def close(self):
        self._plan.closed=True; self._plan.active=None
        try: self._torch.npu.synchronize()
        finally:
            self._slots.clear(); self._globals.clear(); self._aux=(); self._regs.clear()


@contextmanager
def open_store(torch,npu,lib,*,authorize,workspace_reserve_bytes,process_limit_bytes,verify_upload=False):
    """One store per private worker process, in the caller's checked offline runtime.

    authorize() must validate the named live lease/host/card/deadline. Process
    limit and activation/runtime reserve are explicit byte limits, not inferred
    from the nominal 32 GiB board. Set verify_upload=True in an independently
    timed diagnostic pass to compare complete device storage byte digests. No
    CPU fallback, no automatic reclamation/retry on memory or identity failure.
    A separate production probe must still check weights in use, per-layer
    numerical stations, actual peak memory, full NFE, stream and worker timing.
    """
    _authorize(authorize); bp._runtime_guard(torch)
    need(type(verify_upload) is bool,'verify_upload must be boolean')
    _memory(torch,STORE_PAYLOAD_BYTES,workspace_reserve_bytes,process_limit_bytes)
    with torch.inference_mode(),ExitStack() as stack:
        ck=stack.enter_context(bp.trusted_checkpoint()); layers,g=layout(ck[1]); _authorize(authorize)
        regs=_register_once(stack,lib)
        store=_Store(torch,npu,lib,ck,layers,g,regs,authorize,workspace_reserve_bytes,process_limit_bytes,verify_upload)
        stack.callback(store.close); yield store.initialize()
