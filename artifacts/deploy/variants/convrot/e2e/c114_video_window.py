"""C114: one original FL2VA spatial decode of a seven-token latent window.

The untouched native tiled_decode owns selection, decode, blends and crop.
Observers may refuse but never provide substitute tiles or stitch the result.
Every one of the 288 genuine attention sites must pass the same four C103
legs before its original projection receives the clean Half result. This is
an untrimmed, local raw window, not temporal streaming or a playable clip.
"""
from __future__ import annotations

import argparse
import ctypes
import importlib
import json
import math
import os
import re
import signal
import time
import traceback
import warnings
from contextlib import ExitStack, contextmanager
from pathlib import Path

if __package__:
    from . import c103_decoder_tile as tile
else:
    import c103_decoder_tile as tile

fa, pin, need, sha = tile.fa, tile.pin, tile.need, tile.sha
RUN, PARENT = 'e2e20261210c114', 'e2e20261210c112'
ROOT = Path('/home/h3-convrot-i8-'+RUN)
BUDGET, MARGIN, CLEANUP_RESERVE = 600,730,20
C103_ROOT = Path('/home/h3-convrot-i8-e2e20261210c103')
C103_COMMENT = '7587597203'
C103_RECEIPT = 'a6e1834ce1b69a999c4393d3e036138abe0b14aad60aa7d64c3901499498882f'
C103_GATE = '6665a686347015361ee3e8cae20e6f4c08432b126092492e643a5011c1a51d1b'
PINS = {**tile.PINS,'c103_decoder_tile.py':'73ba08db246c9216e134ace587c43bacf6b1927e4484036fc09d42909ea9060c'}
MANIFEST = tile.MANIFEST | {'c114_video_window.py'}
LATENT, OUTPUT = (1,24,7,28,50), (1,3,28,448,800)
SEED = 114701241
LATENT_SHA = '2f918ddc81c2c05672aeb68e4d88d2ff3cf426dcbb66e1183061957bf344642f'
BOUNDARY_SHA = ('218dfd3e91479225ae391f04910697f500a661651c750392b8482e91c9fce690',
                'd607d79f5b9b274e068bafc7ad49fb075dc7e1bdd91ad70506a1efad441b5145')
Y, X = (0,192), (0,176,352,544)
YO, XO = (64,), (80,80,64)
PIXELS, RATIO = 256,16
N_TILES = len(X)*len(Y)
METHODS = ('split_tiles','_run_tile_tasks','decode','blend','tiled_decode')


def registration(cases):
    need('c114' in cases.CASES,'C114 fresh C112 lease/Issue case absent')
    files,comment=tuple(cases.files('c114')),cases.comment('c114')
    need(cases.CASES['c114'][:3]==('c114_video_window',BUDGET,MARGIN) and cases.parent('c114')==PARENT
         and set(files)==MANIFEST and len(files)==len(MANIFEST) and re.fullmatch('[1-9][0-9]{0,15}',comment)
         and comment not in {C103_COMMENT,cases.COMMENT} and all(comment!=cases.comment(k) for k in cases.CASES if k!='c114'),
         'wrong C114 fresh source manifest/lease/Issue binding')
    return comment


def history(replay, raw, gate, bridge):
    need(sha(raw)==C103_RECEIPT and sha(gate)==C103_GATE,'changed original C103 receipt or execution gate')
    d=replay.d
    r,g=d._json(raw),d._json(gate)
    sources=g['sources']
    need(set(g)=={'scope','run_id','start_comment','project_in_progress_verified','lease','clock','sources',
                 'cann_env_sha256','bridge_sha256'} and g['project_in_progress_verified'] is True
         and (g['run_id'],g['scope'],g['start_comment'],g['cann_env_sha256'],g['bridge_sha256'])==
         (tile.RUN,'convrot_ts58_card0_c103','https://github.com/lvyufeng/h3-910a/issues/30#issuecomment-'+C103_COMMENT,pin.FULL_CANN,bridge)
         and (g['lease']['host'],g['lease']['pool'],g['lease']['note'])==('ts-58','dormant','#30:e2e20261210c109')
         and set(sources)==tile.MANIFEST and all(type(x) is str and re.fullmatch('[0-9a-f]{64}',x) for x in sources.values())
         and all(sources[k]==v for k,v in PINS.items()),'C103 ancestry/source inventory differs')
    w,m=r['native_tile_walk'],r['residency']
    expected=list(range(tile.BLOCKS))
    need((r['run_id'],r['parent'],r['issue_comment'],r['schema'],r['phase'],r['disposition'])==
         (tile.RUN,'e2e20261210c109',C103_COMMENT,'h3.convrot.c103_decoder_tile/v1','original_single_native_tile_returned','ONE_AUDITED_RAW_VIDEO_TILE_ONLY')
         and all(r[k] is True for k in ('completed','one_raw_native_tile_completed','original_hook_restored','planned_extent_passed',
                                        'original_payload_file_stamps_preserved','model_weights_loaded'))
         and all(r[k] is False for k in ('full_clip','audio_decoded','decoder_enrolled','model_precision_approved','tile_outputs_exported',
                                         'new_object_compiled','model_activations_exported'))
         and r['denoiser_forwards']==0 and r['source_sha256']==tile.PINS and r['video_source_objects']==18
         and r['runtime']['device_scope']=='Ascend910A/physical0' and r['runtime']['process_math_modes_restored'] is r['scope']['restored'] is True
         and m['restored'] is True and m['mode']=='all_36' and m['cap']==tile.CAP and m['peak_reserved_bytes']<=tile.CAP
         and r['wrapper_sha256']==d.WRAPPER_SHA and r['original_video_weight_sha256']==d.WEIGHTS['video_vae/source/model.safetensors'][1]
         and r['release_manifest_sha256']==d.ROLE_MANIFEST_SHA and r['tile_input']['normalized_sha256']==replay.LATENT_SHA
         and r['history']['receipt_sha256']==tile.C101_RECEIPT and r['history']['execution_gate_sha256']==tile.C101_GATE
         and w['planned_blocks']==tile.BLOCKS and w['last_original_graph_state']=='tile:out' and w['observed_last_active_block'] is None
         and all(w[k]==expected for k in ('blocks_entered','blocks_completed','qualified_attention_returns','blocks_past_original_attention_projection'))
         and set(w['sites'])=={str(i) for i in expected},'missing complete original C103 tile proof')
    for s in w['sites'].values():
        tile._check_site(s)
    out=r['raw_tile_output']
    need(out['shape']==list(tile.PIXELS) and out['dtype']=='torch.float32' and out['elements']==tile.TILE_WORDS
         and out['finite'] is out['nonzero'] is True and set(w['stations'])=={'post_quant','embed','norm','projection'},
         'C103 did not return one raw native tile')
    return sources,dict(receipt_sha256=C103_RECEIPT,execution_gate_sha256=C103_GATE,c103_tile_wall_s=w['audited_walk_sync_wall_s'],
                        c103_peak_reserved_bytes=m['peak_reserved_bytes'],c103_original_fp32_bytes=r['original_fp32_parameter_bytes'],
                        old_gate_is_historical_only=True)


def spatial_plan():
    """Predeclared native grid; crop extents independent of returned tensors."""
    for start,overlap,extent in ((Y,YO,OUTPUT[-2]),(X,XO,OUTPUT[-1])):
        need(start[0]==0 and start[-1]+PIXELS==extent and
             tuple(b-a for a,b in zip(start,start[1:]))==tuple(PIXELS-v for v in overlap)
             and all(s%RATIO==0 for s in start),'invalid original 910A native grid')
    rows=[]
    for i,y in enumerate(Y):
        for j,x in enumerate(X):
            rows.append((y,x,PIXELS-(YO[i] if i<len(YO) else 0),PIXELS-(XO[j] if j<len(XO) else 0)))
    need(len(rows)==N_TILES==8 and sum(h*w for _,_,h,w in rows)==OUTPUT[-2]*OUTPUT[-1],'native spatial crop coverage gap')
    return tuple(rows)


def blend_plan():
    calls=[]
    for i in range(len(Y)):
        for j in range(len(X)):
            cur=i*len(X)+j
            if i:
                calls.append((cur,cur-len(X),-2,YO[i-1]))
            if j:
                calls.append((cur,cur-1,-1,XO[j-1]))
    return tuple(calls)


def frozen_latent(np):
    rng=np.random.Generator(np.random.PCG64(SEED))
    z=rng.integers(-384,385,size=LATENT,dtype=np.int16).astype('<f4')*np.float32(1/256)
    grid=spatial_plan()
    edge=[]
    for y,x,_,_ in (grid[0],grid[-1]):
        a,b=y//RATIO,x//RATIO
        edge.append(sha(np.ascontiguousarray(z[...,a:a+16,b:b+16])))
    need(z.shape==LATENT and sha(z)==LATENT_SHA and tuple(edge)==BOUNDARY_SHA,'changed diagnostic window/edge fixtures')
    return z


def _view(x):
    """Local view identity; pointers never serialized."""
    return (x.device,x.dtype,tuple(x.shape),tuple(x.stride()),x.storage_offset(),x.untyped_storage().data_ptr())


def _check_input_view(t,x,z,index):
    y,w,_,_=spatial_plan()[index]
    i,j=y//RATIO,w//RATIO
    expected=z[...,i:i+16,j:j+16]
    need(expected.shape==tile.TILE and x.dtype==t.float32 and _view(expected)==_view(x),
         'original native tile slice storage/offset/stride changed at '+str(index))
    return dict(tile_index=index,latent_y=i,latent_x=j,input_shape=list(x.shape),pixel_y=y,pixel_x=w,exact_native_slice_view=True)


def _words(t,a,b):
    need(a.shape==b.shape and a.dtype==b.dtype==t.float32 and a.device==b.device,'native FP32 word comparison ABI changed')
    return int((a.contiguous().view(t.int32)!=b.contiguous().view(t.int32)).sum())


def _range(x,dim,lo,hi):
    axis=dim%x.ndim
    slices=[slice(None)]*x.ndim
    slices[axis]=slice(lo,hi)
    return x[tuple(slices)]


def check_blend(t,a,b,result,axis,n):
    # Interior midpoint must be the actual Float blend of the two lines.
    # Probe 0 with explicit x*1+y*0 to preserve signed-zero behavior.
    last=a.shape[axis]
    need(a.shape==b.shape==result.shape and a.dtype==b.dtype==result.dtype==t.float32
         and type(n) is int and n in (64,80) and axis in (-2,-1) and last==PIXELS,
         'wrong native blend input/output/overlap ABI')
    plane=lambda x,p: x.select(axis,p)
    start=_words(t,plane(result,0),plane(a,last-n)*1.+plane(b,0)*0.)
    mid=n//2
    middle=_words(t,plane(result,mid),plane(a,last-n+mid)*.5+plane(b,mid)*.5)
    body_a=_range(result,axis,n,None)
    body_b=_range(b,axis,n,None)
    body=_words(t,body_a,body_b)
    return dict(first_line_word_differences=start,midpoint_word_differences=middle,unchanged_body_word_differences=body,
                line_words=plane(result,0).numel(),untouched_body_words=body_a.numel())


def check_crops(t,out,tiles,post_blend,r):
    need(out.shape==OUTPUT and out.dtype==t.float32 and len(tiles)==N_TILES,'native returned spatial extent changed')
    # Two different lineage inputs are retained: the source's immutable
    # tile table and each tile immediately after its last spatial blend.
    need(set(post_blend)==set(range(1,N_TILES)),'missing last blend source for an output crop')
    total=diff=0
    r['regions']=[]
    for index,(y,x,h,w) in enumerate(spatial_plan()):
        want=post_blend.get(index,tiles[index])[...,:h,:w]
        segment=out[...,y:y+h,x:x+w]
        words=segment.numel()
        bad=_words(t,segment,want)
        r['regions'].append(dict(tile=index,y=y,x=x,height=h,width=w,words=words,different=bad))
        total+=words
        diff+=bad
    r.update(checked_words=total,different_words=diff)
    need(total==math.prod(OUTPUT) and diff==0,'native spatial crop assembly disagrees with its post-blend tiles')


def _failed_scalar_record(value):
    """Keep even a nonfinite rejected site JSON-safe; never export a tensor."""
    if isinstance(value,dict):
        return {k:_failed_scalar_record(v) for k,v in value.items()}
    if isinstance(value,(list,tuple)):
        return [_failed_scalar_record(v) for v in value]
    if type(value) is float:
        return value if math.isfinite(value) else None
    return value if value is None or type(value) in (int,bool,str) else None


def _site_summary(full):
    # Successful records omit redundant per-leg structures. The first
    # incomplete site retains all available scalar leg results separately.
    refs=('strict_c77_metrics','independent_tree_metrics')
    legs=full['legs']
    return dict(passed=True,actual_keys=fa.LIVE,queries=fa.H*fa.LIVE,checked_half_words=fa.WORDS,checked_lse_words=fa.H*fa.LIVE,
                qk_calls_per_leg=64,pv_calls_per_leg=512,
                fp32_reference_agreement_max_abs=full['reference']['agreement_max_abs'],
                max_abs_each_ref=[max(legs[name][k]['max_abs'] for name in tile.LEGS) for k in refs],
                max_rrmse_each_ref=[max(legs[name][k]['max_row_relative_rmse'] for name in tile.LEGS) for k in refs],
                floor_max_abs_each_ref=[max(legs[name][k]['floor_max_abs'] for name in tile.LEGS) for k in refs],
                half_word_differences=[legs[name]['full_live_half_word_differences_vs_clean'] for name in tile.LEGS],
                lse_word_differences=[legs[name]['full_live_lse_word_differences_vs_clean'] for name in tile.LEGS])


class Window:
    """Observers around bound source-native methods. No observer alters data."""
    def __init__(self,t,replay,inner,dec,blocks,dev,auth,r):
        self.t,self.replay,self.inner,self.dec,self.blocks,self.dev,self.auth,self.r=t,replay,inner,dec,blocks,dev,auth,r
        self.stream=int(t.npu.current_stream().npu_stream)
        self.window=None
        self.walk=None
        self.running_tiles=False
        self.dispatch_seen=False
        self.tiles=[]
        self.post_blend={}
        self.splits=[]
        self.blends=[]
        self.calls=blend_plan()
        self.report=r['spatial_walk']=dict(tiles=[],native_splits=self.splits,native_blends=self.blends,
                                          actual_qualified_sites=0,native_dispatch_calls=0,sites_gate_legs=list(tile.LEGS),
                                          first_failed_site=None)
        need(self.stream>0,'missing native compute stream')

    def guard(self):
        t=self.t
        need(self.auth() is True and t.is_autocast_enabled('npu') and t.get_autocast_dtype('npu')==t.float16
             and int(t.npu.current_stream().npu_stream)==self.stream and t.npu.max_memory_reserved(0)<=tile.CAP,
             'C114 native stream, Half projection scope, lease or HBM cap changed')

    def split(self,fn,n,is_decoder=False):
        self.guard()
        axis=len(self.splits)
        need(self.window is not None and not self.dispatch_seen and axis<2 and is_decoder is True and n==OUTPUT[-2+axis],
             'unexpected native spatial split call/order')
        out=fn(n,is_decoder)
        starts,ovs=(Y,YO) if axis==0 else (X,XO)
        need(tuple(map(tuple,out))==(starts,(PIXELS,)*len(starts),ovs),'original native tile starts or overlap changed')
        self.splits.append(dict(axis=('y','x')[axis],starts=list(starts),size=PIXELS,overlap=list(ovs)))
        return out

    def dispatch(self,fn,inputs,indices,forward,stack_tiling,cls_agg=None):
        self.guard()
        need(len(self.splits)==2 and not self.dispatch_seen and not self.running_tiles and not self.tiles
             and stack_tiling is False and cls_agg is None and len(inputs)==N_TILES and tuple(indices)==tuple(range(N_TILES))
             and forward is self.inner.decode,'native tile dispatch is not eight original sequential SP1 calls')
        self.dispatch_seen=True
        self.report['native_dispatch_calls']=1
        self.report['actual_tile_indices']=list(indices)
        for i,x in enumerate(inputs):
            _check_input_view(self.t,x,self.window,i)
        self.running_tiles=True
        try:
            out=fn(inputs,indices,forward,stack_tiling,cls_agg)
        finally:
            self.running_tiles=False
        need(len(out)==N_TILES and all(x is y for x,y in zip(out,self.tiles,strict=True)),
             'native dispatch did not return the eight original decoded tiles')
        return out

    def decode(self,fn,z):
        self.guard()
        t=self.t
        index=len(self.tiles)
        need(self.running_tiles and self.walk is None and index<N_TILES,'unexpected original decode invocation')
        sub=_check_input_view(t,z,self.window,index)
        self.report['tiles'].append(sub)
        self.r['phase']='original_tile_'+str(index)
        walk=tile.Walk(tile.BLOCKS,sub)
        self.walk=walk
        begin=time.monotonic_ns()
        try:
            with ExitStack() as stack:
                tile._install_hooks(stack,t,self.replay,self.inner,self.dec,self.blocks,walk,self.dev,self.auth,self.r)
                out=fn(z)
            walk.finish(True)
            sub['raw_output']=tile._tensor(t,out,self.dev,tile.PIXELS,(t.float32,))
            need(out.is_contiguous() and out.numel()==tile.TILE_WORDS and bool((out!=0).any()),'incomplete original raw tile output')
            sub['raw_output'].update(nonzero=True,min=float(out.amin()),max=float(out.amax()))
            self.tiles.append(out)
            return out
        finally:
            sub.update(last_original_graph_state=walk.state,observed_last_active_block=walk.active,
                       audited_tile_wall_s=(time.monotonic_ns()-begin)/1e9)
            self.walk=None

    def flash(self,q,k,v,causal=False,mask_mod=None,block_sparse=None,aux_tensors=None):
        t,walk=self.t,self.walk
        need(walk is not None and self.running_tiles,'attention outside one original C114 tile')
        i=walk.start_fa()
        j=len(self.tiles)
        self.r['phase']=f'tile_{j}_qualify_attention_{i}'
        r={}
        start=time.monotonic_ns()
        try:
            self.guard()
            need(causal is False and mask_mod is block_sparse is aux_tensors is None
                 and all(x.shape==tile.ATTN_SHAPE and x.dtype==t.float16 and x.device==self.dev for x in (q,k,v)),
                 'unsupported original native D64 attention geometry or mask')
            with t.autocast('npu',enabled=False):
                out=fa.qualify_site(self.replay,t,q,k,v,authorize=self.auth,report=r)
                check=tile._gate_summary(r)
                tile._check_site(check)
                need(out.device==self.dev and out.shape==tile.ATTN_SHAPE and out.dtype==t.float16 and out.is_contiguous(),
                     'wrong qualified native Half return ABI')
                s=_site_summary(check)
            self.guard()
            walk.pass_fa(i)
        except (Exception,SystemExit):
            self.report['first_failed_site']=dict(tile=j,block=i,partial_scalar_gate=_failed_scalar_record(tile._gate_summary(r)))
            raise
        walk.r['sites'][str(i)]=dict(s,wall_s=(time.monotonic_ns()-start)/1e9)
        self.report['actual_qualified_sites']+=1
        return out

    def blend(self,fn,a,b,blend_extent,dim):
        self.guard()
        now=len(self.blends)
        need(not self.running_tiles and len(self.tiles)==N_TILES and now<len(self.calls),'blend outside original spatial assembly')
        cur,prev,axis,n=self.calls[now]
        r=dict(tile=cur,previous_raw_tile=prev,axis=axis,overlap=n)
        self.blends.append(r)
        self.r['phase']='original_spatial_blend_'+str(now)
        want=self.post_blend.get(cur,self.tiles[cur])
        need((dim,blend_extent)==(axis,n) and _view(a)==_view(self.tiles[prev]) and _view(b)==_view(want),
             'native blend source/vertical-before-horizontal order changed')
        out=fn(a,b,blend_extent,dim)
        r.update(check_blend(self.t,a,b,out,axis,n))
        need(all(r[k]==0 for k in ('first_line_word_differences','midpoint_word_differences','unchanged_body_word_differences')),
             'native overlap seam or untouched remainder differs')
        self.post_blend[cur]=out
        r['passed']=True
        return out

    def finish(self,out):
        need(self.dispatch_seen and len(self.tiles)==N_TILES and self.walk is None and not self.running_tiles
             and len(self.blends)==len(self.calls)==10 and all(x.get('passed') is True for x in self.blends)
             and self.report['actual_qualified_sites']==N_TILES*tile.BLOCKS==288,'incomplete native C114 spatial decode')
        for i,r in enumerate(self.report['tiles']):
            need(r['tile_index']==i and len(r['sites'])==tile.BLOCKS and r['blocks_completed']==list(range(tile.BLOCKS))
                 and r['last_original_graph_state']=='tile:out','native tile boundary or block traversal incomplete')
        row=tile._tensor(self.t,out,self.dev,OUTPUT,(self.t.float32,))
        need(out.is_contiguous() and bool((out!=0).any()),'empty native spatial-window output')
        row.update(nonzero=True,min=float(out.amin()),max=float(out.amax()))
        self.report['native_window_output']=row
        check_crops(self.t,out,self.tiles,self.post_blend,self.report.setdefault('native_crop_proof',{}))


@contextmanager
def observers(inner,native,window,r):
    original={}
    for name in METHODS:
        f=getattr(inner,name)
        need(name not in vars(inner) and f.__self__ is inner and f.__func__ is getattr(type(inner),name)
             and Path(f.__code__.co_filename).resolve()==native,'not an original native spatial method: '+name)
        original[name]=f
    r['native_methods_restored']=False
    try:
        with ExitStack() as stack:
            def wrap(name,observe):
                fn=original[name]
                def call(*args,**kw):
                    return observe(fn,*args,**kw)
                setattr(inner,name,call)
                stack.callback(delattr,inner,name)
            for name,observer in (('split_tiles',window.split),('_run_tile_tasks',window.dispatch),('decode',window.decode),('blend',window.blend)):
                wrap(name,observer)
            yield original['tiled_decode']
    finally:
        r['native_methods_restored']=all(name not in vars(inner) and getattr(inner,name)==f for name,f in original.items())


@contextmanager
def _scope(c,guards,replay,auth,r):
    d=replay.d
    before=replay.ROOT,d.CANN_SHA
    need(before==(pin.C70_ROOT,pin.BAD_CANN) and d.CANN_ENV==pin.CANN_ENV==c.SDK/'set_env.sh'
         and auth() is True and guards.CANN==pin.FULL_CANN==sha(c.read_small(d.CANN_ENV.resolve(strict=True),128<<10)),
         'C114 original target guard or fresh CANN gate failed')
    r['scope']=dict(restored=False,canonical_cann_verified=True)
    replay.ROOT,d.CANN_SHA=ROOT,pin.FULL_CANN
    try:
        yield
    finally:
        replay.ROOT,d.CANN_SHA=before
        r['scope']['restored']=(replay.ROOT,d.CANN_SHA)==before


def attempt(t,npu,np,replay,auth,r):
    d=replay.d
    d._target(ROOT,auth)
    r['acl_precision_mode_observed']=d._runtime(t,npu)
    r['phase']='verify_original_video_sources_and_weights'
    start=time.monotonic_ns()
    roles,stamps=replay._video_identities(auth)
    r.update(video_source_objects=len(roles),original_video_weight_sha256=d.WEIGHTS['video_vae/source/model.safetensors'][1],
             release_manifest_sha256=d.ROLE_MANIFEST_SHA,weight_verification_s=(time.monotonic_ns()-start)/1e9)
    wrapper=d._private_wrapper(ROOT)
    cpu,dev=t.device('cpu'),t.device('npu:0')
    r['phase']='load_original_video_decoder_only'
    start=time.monotonic_ns()
    model=wrapper.MiniMaxH3VideoVAE(str(d.MODEL/'video_vae'),device=dev,load_device=cpu,
                                    encode_only=False,decode_only=True,trust_remote_code=True).eval()
    mods=d._loaded_bundle(model,'video_vae',roles,ROOT)
    d._verify_stamps(stamps)
    fp32=d._fp32_modules(t,model,cpu)
    r.update(model_weights_loaded=True,wrapper_sha256=d.WRAPPER_SHA,cpu_load_wall_s=(time.monotonic_ns()-start)/1e9,
             original_fp32_parameter_bytes=fp32)
    inner,dec,blocks=tile._architecture(t,replay,model,mods)
    need(inner.parallel_tiling and not inner.stack_tiling and inner.decoder_tile_overlap_min==64
         and fp32==r['history']['c103_original_fp32_bytes'],'original spatial-mode or FP32 parameter census changed')
    # Reject before staging if the whole decode-only bank will not fit. There
    # is deliberately no prefix, new timing path, or second attempt here.
    _,full=tile._snapshot((inner.post_quant_conv,dec))
    _,prefix=tile._snapshot(tile._prefix_modules(t,inner,dec,blocks))
    free,_=map(int,t.npu.mem_get_info(0))
    r['phase']='check_whole_window_residency'
    p=tile._plan(full,prefix,free,int(t.npu.memory_reserved(0)))
    r['memory_preflight']=p
    need(p['planned_blocks']==tile.BLOCKS,'original whole spatial window requires all 36 resident original blocks')
    host=frozen_latent(np)
    r['input']=dict(shape=list(LATENT),dtype='torch.float32',normalized_sha256=LATENT_SHA,seed=SEED,
                    first_normalized_tile_sha256=BOUNDARY_SHA[0],last_normalized_tile_sha256=BOUNDARY_SHA[1],
                    synthetic_not_terminal_sampler_rows=True)
    original=mods['flash'].flash_attn
    r['original_flash_hook_restored']=False
    t.npu.reset_peak_memory_stats(0)
    try:
        with tile._resident(t,replay,wrapper,model,inner,dec,blocks,auth,r) as limit:
            need(limit==tile.BLOCKS,'native full decoder residency changed after preflight')
            w=Window(t,replay,inner,dec,blocks,dev,auth,r)
            source=t.from_numpy(host).to(dev)
            start=time.monotonic_ns()
            r['phase']='original_tiled_decode'
            with observers(inner,Path(mods['klvae'].__file__).resolve(strict=True),w,r) as native, \
                 d._video_fa(model,mods,w.flash),t.autocast('npu',dtype=t.float16):
                w.window=model._denormalize_latent(source)
                tile._tensor(t,w.window,dev,LATENT,(t.float32,))
                out=native(w.window)
            t.npu.synchronize()
            r['guarded_native_tiled_decode_wall_s']=(time.monotonic_ns()-start)/1e9
            r['phase']='verify_all_native_crops_and_window_output'
            w.finish(out)
            del out,w
    finally:
        r['original_flash_hook_restored']=mods['flash'].flash_attn is mods['attention'].flash_attn is original
        d._verify_stamps(stamps)
        r['original_payload_file_stamps_preserved']=True
    need(auth() is True and r['original_flash_hook_restored'] and r['native_methods_restored'] and r['residency']['restored']
         and d._fp32_modules(t,model,cpu)==fp32,'incomplete native window teardown or CPU masters changed')


def _sources(c,replay,now,old):
    need(not os.path.lexists(ROOT/'__pycache__') and set(now)==MANIFEST,'wrong fresh C114 source inventory')
    for name,p in old.items():
        if name!='round43_cases.py':
            need(now[name]==sha(c.read_small(ROOT/name,128<<10,private=True))==p,'C103 dependency changed: '+name)
    for m in (tile,fa,fa.base,fa.old,fa.old.kernel,fa.old.kernel.c79,fa.c83,pin,fa.wide,replay,replay.d,replay.c64,replay.c58,replay.plain):
        f=Path(m.__file__).resolve(strict=True)
        need(f.parent==ROOT and f.name in PINS,'loaded C114 dependency outside bound private source')
    need(replay.TILE==tile.TILE and replay.G.live==fa.LIVE and replay.MAX_ABS==fa.ABS==2.**-9 and replay.MAX_RRMSE==fa.RRMSE==.02,
         'original decoder geometry or quality limit differs')


def main(argv=None):
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--diagnostic',required=True,action='store_true')
    ap.parse_args(argv)
    import round43_cases as cases
    import round43_guard as guards
    import run_i8_micro as c
    c.check_private_runtime_root(ROOT,__file__)
    comment=registration(cases)
    need(c.read_small(ROOT/'launcher-started',64,private=True)==(RUN+'\n').encode(),'wrong fresh C114 one-shot marker')
    c.write_new(ROOT/'attempt.json',json.dumps(dict(run_id=RUN,pid=os.getpid())).encode())
    signal.signal(signal.SIGTERM,c.stop_on_term)
    start=time.monotonic_ns()
    deadline=start+(BUDGET-CLEANUP_RESERVE)*10**9
    r=dict(schema='h3.convrot.c114_video_window/v1',run_id=RUN,parent=PARENT,issue_comment=comment,phase='fresh_lease_and_original_C103',
           completed=False,disposition='REJECT_OR_INCOMPLETE',native_spatial_window_completed=False,full_clip=False,audio_decoded=False,
           temporal_stitching_or_trim=False,window_outputs_exported=False,model_activations_exported=False,decoder_enrolled=False,
           model_weights_loaded=False,model_precision_approved=False,new_object_compiled=False,denoiser_forwards=0,wall_budget_s=BUDGET,
           timing_scope='one native spatial-window walk including strict per-site oracles/observer checks; not clean inference or clip latency',
           numerics=dict(absolute_limit=fa.ABS,relative_row_rmse_limit=fa.RRMSE,independent_fp32_references=2,
                         components_per_reference=768,all_key_rows=fa.LIVE,nearest_half_floor_exemptions=False))
    try:
        fresh=guards.verified(ROOT,'c114')
        def auth():
            return fresh() is True and time.monotonic_ns()<deadline
        need(auth() is True,'fresh C114 lease or cleanup margin absent')
        replay=importlib.import_module('c70_fenced_decoder_fa')
        old,r['history']=history(replay,c.read_generated(C103_ROOT/'receipt.json',256<<10,root=C103_ROOT),
                                 c.read_generated(C103_ROOT/'execution-gate.json',16<<10,root=C103_ROOT),c.BRIDGE_SHA)
        g=replay.d._json(c.read_small(ROOT/'execution-gate.json',16<<10,private=True))
        _sources(c,replay,g['sources'],old)
        r['source_sha256']=PINS
        with _scope(c,guards,replay,auth,r):
            replay._private_hf(c)
            so=c.RUNTIME/'site/sentencepiece.libs/libgomp-dcaa4144.so.1.0.0'
            need(sha(c.read_small(so,4<<20))==replay.GOMP_SHA,'wrong original OpenMP')
            omp=ctypes.CDLL(str(so),mode=ctypes.RTLD_GLOBAL)
            def work(t,npu,_platform,_tik,_objdump,_lib):
                import numpy as np
                with t.inference_mode(),warnings.catch_warnings():
                    warnings.filterwarnings('error',message=r'(?is).*(fallback|fall\s*back|not.*supported).*CPU.*')
                    r['phase']='fresh_C101_native_synthetic_controls'
                    fa.synthetic(replay,t,np,auth,r.setdefault('native_c101_witness',{}))
                    attempt(t,npu,np,replay,auth,r)
            c.with_checked_runtime(r.setdefault('runtime',{}),c.SDK.resolve(strict=True),work)
            need(omp is not None and r['runtime']['process_math_modes_restored'] is True,'C114 private math scope not restored')
        need(fresh() is True and r['scope']['restored'] is True and (time.monotonic_ns()-start)/1e9<BUDGET,
             'C114 actual deadline or private scope teardown failed')
        r.update(completed=True,native_spatial_window_completed=True,disposition='ONE_AUDITED_RAW_SPATIAL_WINDOW_ONLY',
                 phase='eight_original_tiles_native_blend_crop_return')
    except (Exception,SystemExit) as ex:
        r.update(error_type=type(ex).__name__,error=str(ex)[:550])
        c.write_new(ROOT/'private-error.txt',traceback.format_exc().encode()[-9000:])
    r['attempt_wall_s']=(time.monotonic_ns()-start)/1e9
    data=(json.dumps(r,sort_keys=True,allow_nan=False,separators=(',',':'))+'\n').encode()
    need(len(data)<256<<10,'unbounded C114 scalar receipt')
    c.write_new(ROOT/'receipt.json',data)
    return int(not r['completed'])


if __name__=='__main__':
    raise SystemExit(main())
