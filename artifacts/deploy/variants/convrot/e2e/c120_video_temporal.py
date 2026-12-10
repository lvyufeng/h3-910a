"""C120: one full original FL2VA temporal VIDEO component walk on Ascend910A.

The original wrapper and native spatial/temporal methods alone choose windows,
tiles, overlaps, trims and the returned RGB. Witnesses only inspect and refuse.
Every actual attention site has two independent full-key FP32 references;
predeclared boundary sites also require the complete C114 four-leg replay.
No terminal denoise in this diagnostic, no audio/mux or saved RGB.
"""
from __future__ import annotations

import argparse
import ctypes
import hashlib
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
from datetime import datetime
from pathlib import Path
from types import MethodType

if __package__:
    from . import c114_video_window as spatial
else:
    import c114_video_window as spatial

tile, fa, pin, need, sha = spatial.tile, spatial.fa,spatial.pin,spatial.need,spatial.sha
RUN = PARENT = 'e2e20261210c120'
ROOT = Path('/home/h3-convrot-i8-'+RUN)
BUDGET, MARGIN, CLEANUP_RESERVE = 2100,2240,35
# Admission margin above the C103 FP32/Half/reserve plan: native RGB,
# independent quantized pieces, transient windows, and temporal checks.
TEMPORAL_HEADROOM = 768<<20
C114_ROOT = Path('/home/h3-convrot-i8-e2e20261210c114')
C114_GATE = 'fd93be144e3316296b067b53b565571dfc59a7df75423c601a90bf3449d52aae'
C114_RECEIPT = 'e1f81a24086aa7a43f75ace064ff6b2511f6adb5243fc9349177bdd86f60ba39'
C114_COMMENT = '7590202630'
PINS = {**spatial.PINS,'c114_video_window.py':'599fafe1aab8c113e0461f73063fd9cbf66c6010ccceed12d7f41a0002a835d0'}
MANIFEST = spatial.MANIFEST | {'c120_video_temporal.py'}
LATENT, RGB = (1,24,32,28,50),(1,3,107,448,800)
SEED = 120701241
LATENT_SHA = '0e2624152c7606029107b006fb1b322ab56ef83073046d88fc6a664d76952ff6'
WINDOW_SHA = (
    '720024717da2d9e054952f55c166fbf8189de4f4b0c20a01f0d8b31e327e41a4',
    '5758262f53ad83d5c34c84e0f5ace3c7163546da898e04eba9bc77dd19461e14',
    '6b97ab0fb6d33641385b15a2f36bdde50db6a7394137360659e5acd5c44830b2',
    'ded28b36331daa55f046d85405076dcef20c1280bf91cc84f3d4274995c31675',
    'a176189d0ea0fc18531b17ab4a7162d062aeb902b6af3ae9c8d251369570e9fd',
    '90a3dcc68965fb23293e35f9f7dd4fbac6fb7d733a3c76ab7fec7cbf83889a38')
STARTS, LENGTH = (0,5,10,15,20,25),7
HEAD, TAIL = (3,20),(23,28)
CORE, OVERLAP = 17,5
STRICT_WINDOWS = (0,3,5)
STREAM_CALLS = ('decode_base','decode_temporal','_adaptive_decode','_decode_temporal_output_frame_plan','trim_output',*spatial.METHODS)


def registration(cases):
    need('c120' in cases.CASES, 'C120 has no fresh named lease/Issue registration')
    files, comment = tuple(cases.files('c120')),cases.comment('c120')
    need(cases.CASES['c120'][:3]==('c120_video_temporal',BUDGET,MARGIN) and cases.parent('c120')==PARENT
         and len(files)==len(MANIFEST) and set(files)==MANIFEST and re.fullmatch('[1-9][0-9]{0,15}',comment)
         and comment not in {C114_COMMENT,cases.COMMENT} and all(comment!=cases.comment(k) for k in cases.CASES if k!='c120'),
         'wrong C120 fresh manifest/lease/Issue binding')
    return comment


def _strict(window,block):
    return window in STRICT_WINDOWS or block in (0,tile.BLOCKS-1)


def temporal_plan():
    parts=tuple((CORE*i,CORE*(i+1)) for i in range(len(STARTS)))+((CORE*len(STARTS),RGB[2]),)
    need(STARTS[-1]+LENGTH==LATENT[2] and HEAD[1]-HEAD[0]==CORE and TAIL[1]-TAIL[0]==OVERLAP
         and parts[-1][1]-parts[-1][0]==OVERLAP and (LATENT[2]+3)%5==0 and len(STARTS)==6,
         'inconsistent original C120 temporal plan')
    strict=sum(_strict(w,b) for w in range(len(STARTS)) for _ in range(spatial.N_TILES) for b in range(tile.BLOCKS))
    total=len(STARTS)*spatial.N_TILES*tile.BLOCKS
    need((total,strict,total-strict)==(1728,912,816),'wrong temporal attention census')
    return parts,strict,total-strict


def history(replay, raw, gate, bridge_sha):
    need(sha(raw)==C114_RECEIPT and sha(gate)==C114_GATE,'changed original C114 receipt or execution gate')
    d=replay.d
    r,g=d._json(raw),d._json(gate)
    src=g['sources']
    need(set(g)=={'scope','run_id','start_comment','project_in_progress_verified','lease','clock','sources',
                 'cann_env_sha256','bridge_sha256'} and g['project_in_progress_verified'] is True
         and (g['run_id'],g['scope'],g['start_comment'],g['cann_env_sha256'],g['bridge_sha256'])==
         (spatial.RUN,'convrot_ts58_card0_c114','https://github.com/lvyufeng/h3-910a/issues/30#issuecomment-'+C114_COMMENT,pin.FULL_CANN,bridge_sha)
         and (g['lease']['host'],g['lease']['pool'],g['lease']['note'])==('ts-58','dormant','#30:'+spatial.PARENT)
         and set(src)==spatial.MANIFEST and all(type(h) is str and re.fullmatch('[0-9a-f]{64}',h) for h in src.values())
         and all(src[k]==v for k,v in PINS.items()),'wrong historical C114 source/lease manifest')
    m,w,x=r['residency'],r['spatial_walk'],r['input']
    need((r['schema'],r['run_id'],r['parent'],r['issue_comment'],r['disposition'],r['phase'])==
         ('h3.convrot.c114_video_window/v1',spatial.RUN,spatial.PARENT,C114_COMMENT,'ONE_AUDITED_RAW_SPATIAL_WINDOW_ONLY','eight_original_tiles_native_blend_crop_return')
         and all(r[k] is True for k in ('completed','native_spatial_window_completed','model_weights_loaded','native_methods_restored',
                                        'original_flash_hook_restored','original_payload_file_stamps_preserved'))
         and all(r[k] is False for k in ('full_clip','audio_decoded','model_activations_exported','decoder_enrolled',
                                         'window_outputs_exported','temporal_stitching_or_trim','model_precision_approved','new_object_compiled'))
         and r['denoiser_forwards']==0 and r['source_sha256']==spatial.PINS and r['video_source_objects']==18
         and r['runtime']['device_scope']=='Ascend910A/physical0' and r['runtime']['process_math_modes_restored'] is r['scope']['restored'] is True
         and m['restored'] is True and m['cap']==tile.CAP and m['peak_reserved_bytes']<=tile.CAP and m['mode']=='all_36'
         and r['wrapper_sha256']==d.WRAPPER_SHA and r['release_manifest_sha256']==d.ROLE_MANIFEST_SHA
         and r['original_video_weight_sha256']==d.WEIGHTS['video_vae/source/model.safetensors'][1]
         and (x['shape'],x['normalized_sha256'],x['seed'])==(list(spatial.LATENT),spatial.LATENT_SHA,spatial.SEED)
         and r['history']['receipt_sha256']==spatial.C103_RECEIPT and r['history']['execution_gate_sha256']==spatial.C103_GATE,
         'missing historical C114 real spatial-only pass/restoration')
    out,crop=w['native_window_output'],w['native_crop_proof']
    need(w['actual_qualified_sites']==288 and w['actual_tile_indices']==list(range(8)) and w['first_failed_site'] is None
         and w['sites_gate_legs']==list(tile.LEGS) and len(w['tiles'])==8 and w['native_dispatch_calls']==1
         and out['shape']==list(spatial.OUTPUT) and out['dtype']=='torch.float32' and out['elements']==math.prod(spatial.OUTPUT)
         and out['finite'] is out['nonzero'] is True and crop['checked_words']==out['elements'] and crop['different_words']==0
         and len(crop['regions'])==8 and all(z['different']==0 for z in crop['regions'])
         and tuple((p['tile'],p['previous_raw_tile'],p['axis'],p['overlap']) for p in w['native_blends'])==spatial.blend_plan()
         and all(p['passed'] is True for p in w['native_blends']),'C114 spatial window/assembly proof changed')
    for i,p in enumerate(w['tiles']):
        need(p['tile_index']==i and p['blocks_completed']==p['qualified_attention_returns']==list(range(36))
             and p['exact_native_slice_view'] is True and set(p['sites'])=={str(k) for k in range(36)},'C114 missing genuine layer visits')
        for s in p['sites'].values():
            need(s['passed'] is True and (s['actual_keys'],s['checked_half_words'],s['checked_lse_words'])==(fa.LIVE,fa.WORDS,fa.H*fa.LIVE)
                 and s['half_word_differences']==s['lse_word_differences']==[0]*4
                 and all(len(s[k])==2 for k in ('max_abs_each_ref','max_rrmse_each_ref','floor_max_abs_each_ref'))
                 and max(s['max_abs_each_ref']+s['floor_max_abs_each_ref'])<=fa.ABS and max(s['max_rrmse_each_ref'])<=fa.RRMSE,
                 'C114 strict four-leg attention evidence differs')
    elapsed=r['guarded_native_tiled_decode_wall_s']
    setup=r['attempt_wall_s']-elapsed
    need(0.<elapsed<r['attempt_wall_s']<spatial.BUDGET,'invalid historical C114 wall scope')
    return src,dict(receipt_sha256=C114_RECEIPT,execution_gate_sha256=C114_GATE,old_gate_is_historical_only=True,
                    guarded_c114_window_s=elapsed,c114_outside_window_s=setup,original_fp32_parameter_bytes=r['original_fp32_parameter_bytes'],
                    c114_peak_reserved_bytes=m['peak_reserved_bytes'])


def fixture(np):
    rng=np.random.Generator(np.random.PCG64(SEED))
    z=rng.integers(-384,385,size=LATENT,dtype=np.int16).astype('<f4')*np.float32(1/256)
    hashes=tuple(sha(np.ascontiguousarray(z[:,:,i:i+LENGTH])) for i in STARTS)
    need(z.shape==LATENT and sha(z)==LATENT_SHA and hashes==WINDOW_SHA,'changed predeclared synthetic C120 component input')
    return z


def bind_terminal_video_input(t,d,video_rows,audio_rows,*,request_sha256,dit_sha256,sampler_receipt,authorize):
    """Reusable ingress for a separately authorized caller, never used by this CLI.

    Keep the unchanged request/audit and dual-modality terminal row identity
    checks. This helper neither grants runtime permission nor changes the
    public decode/mux entry point; caller must satisfy all remaining gates.
    """
    d._permit(authorize)
    need(d._is_sha(request_sha256) and dit_sha256==d.DIT_SHA,'original request/DiT binding required')
    bound=d._bind_sampler_receipt(sampler_receipt,request_sha256)
    video,audio=d._unpack_terminal_rows(t,video_rows,audio_rows,device=t.device('npu:0'),bound=bound)
    d._permit(authorize)
    return video,audio,bound


def _clean_site(replay,t,q,k,v,auth,r):
    pq,pk,pv=packed=replay._padded(t,q,k,v,t.device('npu:0'))
    need(all(not bool((x[:,:,fa.LIVE:]!=0).any()) for x in packed),'new clean site has noncanonical Q/K/V tail')
    refs=fa._references(replay,t,packed,r.setdefault('reference',{}))
    leg=r['legs']={'clean':{}}
    o,lse=fa.attention(t,pq,pk,pv,auth,leg['clean'])
    got=o.transpose(1,2).contiguous()
    row=leg['clean']
    row['passed']=fa._score(replay,t,got,lse,refs,row)
    ref=r['reference']
    need(ref['compared_components']==768 and ref['fixed_repeat_exact'] is True and ref['violations']==0
         and ref['absolute_limit']==fa.ABS and ref['relative_rmse_limit']==fa.RRMSE and ref['nearest_half_floor_exemption'] is False
         and row['passed'] is row['finite'] is True and row['used_full_live_key_count']==fa.LIVE and row['lse_violations']==0
         and (row['query_rows'],row['qk_cube_calls'],row['pv_cube_calls'])==(fa.H*fa.LIVE,64,512),
         'C120 clean site lacks the original reference or exact live coverage')
    for k in ('strict_c77_metrics','independent_tree_metrics'):
        m=row[k]
        need(m['passed'] is True and m['sampled_components']==768 and m['absolute_limit']==fa.ABS
             and m['relative_rmse_limit']==fa.RRMSE and m['max_abs']<=fa.ABS and m['max_row_relative_rmse']<=fa.RRMSE
             and m['abs_violations']==m['nearest_half_floor_above_cap']==0,
             'C120 clean site rejected by strict independently gated FP32 math: '+k)
    return got


def _scalar_site(report,strict,elapsed):
    keys=('strict_c77_metrics','independent_tree_metrics')
    modes=tile.LEGS if strict else ('clean',)
    rows=[report['legs'][n] for n in modes]
    return dict(mode='four_legs' if strict else 'one_clean_dual_reference',
                max_abs_each_ref=[max(z[k]['max_abs'] for z in rows) for k in keys],
                max_rrmse_each_ref=[max(z[k]['max_row_relative_rmse'] for z in rows) for k in keys],
                max_half_floor_each_ref=[max(z[k]['floor_max_abs'] for z in rows) for k in keys],
                wall_s=elapsed,passed=True)


class SpatialAudit(spatial.Window):
    """Use unchanged C114 spatial observers and per-block graph witness."""
    def __init__(self,*args,index):
        super().__init__(*args)
        self.index=index
        self.strict_count=0
        self.clean_count=0
        self.report['sites_gate_legs']=list(tile.LEGS)  # for designated strict sites only

    def flash(self,q,k,v,causal=False,mask_mod=None,block_sparse=None,aux_tensors=None):
        t,walk=self.t,self.walk
        need(self.running_tiles and walk is not None,'C120 FA is not owned by an original tile')
        i,j=walk.start_fa(),len(self.tiles)
        strict=_strict(self.index,i)
        self.r['phase']=f'window_{self.index}_tile_{j}_attention_{i}'
        r={}
        start=time.monotonic_ns()
        try:
            self.guard()
            need(causal is False and mask_mod is block_sparse is aux_tensors is None
                 and all(x.shape==tile.ATTN_SHAPE and x.dtype==t.float16 and x.device==self.dev for x in (q,k,v)),
                 'unsupported genuine C120 flash arguments')
            with t.autocast('npu',enabled=False):
                if strict:
                    out=fa.qualify_site(self.replay,t,q,k,v,authorize=self.auth,report=r)
                    tile._check_site(tile._gate_summary(r))
                else:
                    out=_clean_site(self.replay,t,q,k,v,self.auth,r)
                need(out.device==self.dev and out.shape==tile.ATTN_SHAPE and out.dtype==t.float16 and out.is_contiguous(),
                     'non-original qualified C120 Half ABI')
            self.guard()
            walk.pass_fa(i)
        except (Exception,SystemExit):
            self.report['first_failed_site']=dict(window=self.index,tile=j,block=i,strict_four_legs=strict,
                detail=spatial._failed_scalar_record(tile._gate_summary(r)))
            raise
        walk.r['sites'][str(i)]=_scalar_site(r,strict,(time.monotonic_ns()-start)/1e9)
        self.report['actual_qualified_sites']+=1
        self.strict_count+=int(strict)
        self.clean_count+=int(not strict)
        return out

    def compact(self):
        out={k:self.report[k] for k in ('actual_qualified_sites','first_failed_site','native_dispatch_calls')}
        out.update(strict_sites=self.strict_count,clean_only_sites=self.clean_count,
                   grid=self.report.get('native_splits'),actual_tile_indices=self.report.get('actual_tile_indices'))
        out['tiles']=rows=[]
        for p in self.report['tiles']:
            s=p['sites']
            rows.append(dict(tile=p['tile_index'],latent_start=[p['latent_y'],p['latent_x']],input_view_verified=p['exact_native_slice_view'],
                blocks_entered=len(p['blocks_entered']),blocks_completed=len(p['blocks_completed']),
                projections_completed=len(p['blocks_past_original_attention_projection']),returned_shape=p.get('raw_output',{}).get('shape'),
                strict_sites=sum(z['mode']=='four_legs' for z in s.values()),clean_only_sites=sum(z['mode']!='four_legs' for z in s.values()),
                max_abs_each_ref=[max((z['max_abs_each_ref'][i] for z in s.values()),default=None) for i in (0,1)],
                max_rrmse_each_ref=[max((z['max_rrmse_each_ref'][i] for z in s.values()),default=None) for i in (0,1)],
                max_half_floor_each_ref=[max((z['max_half_floor_each_ref'][i] for z in s.values()),default=None) for i in (0,1)],
                checked_sites_sorted=sorted(map(int,s)),original_state=p.get('last_original_graph_state')))
        for key in ('native_blends','native_crop_proof','native_window_output'):
            if key in self.report:
                out[key]=self.report[key]
        return out


def _runtime_temporal(inner,model,mods):
    d=mods['klvae']
    need((inner.clip_length,inner.token_drop,inner.token_overlap,inner.tokens_chunk_size,inner.frame_pre_padding,inner.frame_overlap)==(17,3,2,5,3,5)
         and inner.use_3d_conv and inner.decoder_tiling and inner.parallel_tiling and not inner.stack_tiling
         and inner.decoder_tile_overlap_min==64 and not inner.isolated_first_frame and not inner.isolated_last_frame
         and inner.vae_ratio_t==4 and model.parallel_size==1
         and d._resolve_temporal_stream_cat() is True and d._resolve_temporal_cat_dtype() is None,
         'unexpected exact native spatial/temporal configuration')


def _checked_method(m,name,native):
    f=getattr(m,name)
    need(name not in vars(m) and f.__self__ is m and f.__func__ is getattr(type(m),name)
         and Path(f.__code__.co_filename).resolve()==native,'not an original method: '+name)
    return f


def _stat_frame_pairs(t,rgb):
    # Pure scalar evidence, not a quality score. Use zero-based native seams.
    pairs=[(i-1,i) for i in (17,34,51,68,85,102)]
    return [dict(previous=a,current=b,different_uint8_words=int((rgb[:,:,a]!=rgb[:,:,b]).sum())) for a,b in pairs]


class Temporal:
    """Original methods decide producer data; only observers and FA are bound."""
    def __init__(self,t,replay,model,inner,dec,blocks,dev,source,auth,r):
        self.t,self.replay,self.model,self.inner,self.dec,self.blocks,self.dev,self.source,self.auth,self.r = (
            t,replay,model,inner,dec,blocks,dev,source,auth,r)
        self.stream_id=int(t.npu.current_stream().npu_stream)
        need(self.stream_id>0,'missing admitted C120 stream')
        x=inner.processor.transform_rev
        need(len(x.mean)==len(x.std)==3 and all(math.isfinite(float(v)) for v in (*x.mean,*x.std))
             and all(float(v)>0 for v in x.std),'invalid original RGB transform constants')
        self.mean=t.as_tensor(x.mean,dtype=t.float32,device=dev).view(1,3,1,1,1)
        self.std=t.as_tensor(x.std,dtype=t.float32,device=dev).view(1,3,1,1,1)
        self.latent=None
        self.window=None
        self.raw_return=None
        self.next_index=0
        self.preflight_splits=0
        self.actual_tiled=0
        self.tail=None
        self.next_tail=None
        self.current_raw=None
        self.parts=[]
        self.stream_rgb=None
        self.trim_rgb=None
        self.streaming=False
        self.expected_parts=temporal_plan()[0]
        self.report=r['native_temporal']=dict(windows=[],temporal_blends=[],plan_calls=0,native_trim_calls=0,
                                             native_decode_base_calls=0,native_decode_temporal_calls=0,native_stream_calls=0)

    def guard(self):
        t=self.t
        need(self.auth() is True and int(t.npu.current_stream().npu_stream)==self.stream_id
             and t.is_autocast_enabled('npu') and t.get_autocast_dtype('npu')==t.float16
             and t.npu.max_memory_reserved(0)<=tile.CAP,'C120 lease/native stream/autocast/HBM gate failed')

    def denormalize(self,fn,z):
        self.guard()
        need(self.latent is None and self.preflight_splits==2 and z is self.source,'native latent denormalization repeated or detached')
        out=fn(z)
        self.report['denormalized_native_latent']=tile._tensor(self.t,out,self.dev,LATENT,(self.t.float32,))
        self.report['denormalize_calls']=1
        self.latent=out
        return out

    def decode_base(self,fn,z,frame_num=None,process_image=False):
        self.guard()
        need(z is self.latent and frame_num is None and process_image is False and self.report['native_decode_base_calls']==0,
             'native decode_base received synthetic frame override or wrong input')
        self.report['native_decode_base_calls']=1
        out=fn(z,frame_num,process_image)
        need(out is self.trim_rgb,'native decode_base result did not come through the original trim')
        return out

    def decode_temporal(self,fn,z):
        self.guard()
        need(self.report['native_decode_base_calls']==1 and self.report['native_decode_temporal_calls']==0 and z is self.latent,
             'native temporal entry not attached to decode_base')
        self.report['native_decode_temporal_calls']=1
        out=fn(z)
        need(out is self.stream_rgb,'native temporal streaming fork not used')
        return out

    def streaming_decode(self,fn,z,z_head,z_tail,num_chunks,pad_tokens,temporal_cat_dtype):
        self.guard()
        need(z is self.latent and z_head is z_tail is temporal_cat_dtype is None and num_chunks==len(STARTS) and pad_tokens==0
             and self.report['native_decode_temporal_calls']==1 and self.report['native_stream_calls']==0 and not self.streaming,
             'native token trim/pad/chunk route changed')
        self.report['native_stream_calls']=1
        self.report['stream_args']=dict(windows=num_chunks,pad_tokens=pad_tokens,isolated_head=False,isolated_tail=False,forced_concat_dtype=False)
        self.streaming=True
        try:
            out=fn(z,z_head,z_tail,num_chunks,pad_tokens,temporal_cat_dtype)
        finally:
            self.streaming=False
        need(self.next_index==len(STARTS) and self.actual_tiled==len(STARTS) and len(self.parts)==len(STARTS)
             and self.current_raw is self.next_tail is None and len(self.report['temporal_blends'])==len(STARTS)-1
             and self.report['plan_calls']==1 and self.tail is not None,'native stream returned before all spatial/temporal joins')
        self.parts.append(self.quantize(self.tail))
        self.tail=None
        self.stream_rgb=out
        return out

    def frame_plan(self,fn,z,z_head,z_tail,num_chunks,pad_tokens):
        self.guard()
        need(self.streaming and self.report['plan_calls']==0 and z is self.latent and z_head is z_tail is None
             and (num_chunks,pad_tokens)==(6,0),'unexpected original temporal frame-plan call')
        out=fn(z,z_head,z_tail,num_chunks,pad_tokens)
        need(out==(107,0,107),'original 107 frame plan changed')
        self.report['plan_calls']=1
        self.report['native_frame_plan']=dict(total_after_native_piece_trims=out[0],tail_padding_frames_removed=out[1],output_frames=out[2])
        return out

    def trim(self,fn,out,wanted):
        self.guard()
        need(out is self.stream_rgb and out.shape==RGB and wanted==RGB[2] and self.report['native_trim_calls']==0,
             'native trim did not receive the internally planned 107 frames')
        z=fn(out,wanted)
        need(z is out,'unexpected extra manual/legacy trim required')
        self.report['native_trim_calls']=1
        self.trim_rgb=z
        return z

    def quantize(self,x):
        # Read-only independent replay of the pinned native RGB writeback.
        # Do not invoke the original inplace revert on its live input views.
        return ((x-self.mean)/self.std).clamp(0.,1.).mul(255.).round().to(self.t.uint8)

    def split(self,fn,n,is_decoder=False):
        if self.window is not None:
            return self.window.split(fn,n,is_decoder)
        self.guard()
        i=self.preflight_splits
        need(not self.streaming and self.latent is None and i<2 and is_decoder is True and n==RGB[-2+i],
             'unexpected original wrapper spatial census')
        out=fn(n,is_decoder)
        starts,ov=(spatial.Y,spatial.YO) if i==0 else (spatial.X,spatial.XO)
        need(tuple(map(tuple,out))==(starts,(256,)*len(starts),ov),'wrong wrapper grid census')
        self.preflight_splits+=1
        self.report['wrapper_grid_census_calls']=self.preflight_splits
        return out

    def adaptive(self,fn,z):
        self.guard()
        i=self.next_index
        need(self.streaming and self.window is None and i<len(STARTS) and self.report['plan_calls']==1
             and self.current_raw is self.next_tail is None and len(self.parts)==i and self.actual_tiled==i,
             'unexpected original adaptive window order')
        s=STARTS[i]
        need(z.shape==spatial.LATENT and spatial._view(z)==spatial._view(self.latent[:,:,s:s+LENGTH,:,:]),
             'original seven-token window not the declared latent slice')
        area={}
        w=SpatialAudit(self.t,self.replay,self.inner,self.dec,self.blocks,self.dev,self.auth,area,index=i)
        w.window=z
        self.window=w
        self.raw_return=None
        sub=dict(index=i,token_start=s,token_end_exclusive=s+LENGTH,exact_temporal_slice_view=True,completed=False)
        self.report['windows'].append(sub)
        start=time.monotonic_ns()
        try:
            out=fn(z)
            need(out is self.raw_return and self.actual_tiled==i+1,'native adaptive path did not return original tiled output')
            w.finish(out)
            strict_n=spatial.N_TILES*sum(_strict(i,b) for b in range(tile.BLOCKS))
            need((w.strict_count,w.clean_count)==(strict_n,288-strict_n),'wrong actual window gate coverage')
        finally:
            self.window,self.raw_return=None,None
            sub.update(w.compact(),audited_spatial_wall_s=(time.monotonic_ns()-start)/1e9)
            if w.report['first_failed_site'] is not None:
                self.r['phase']=f'window_{i}_attention_rejected'
        del w
        self.next_index+=1
        sub['completed']=True
        sub['raw_frames']=spatial.OUTPUT[2]
        sub['native_main_raw_range']=list(HEAD)
        sub['native_overlap_raw_range']=list(TAIL)
        self.next_tail=out[:,:,TAIL[0]:TAIL[1]].contiguous()
        if i==0:
            self.parts.append(self.quantize(out[:,:,HEAD[0]:HEAD[1]]))
            self.tail,self.next_tail=self.next_tail,None
        else:
            self.current_raw=out
        self.r['phase']=f'window_{i}_spatial_original_returned'
        return out

    def tiled(self,fn,z):
        self.guard()
        need(self.window is not None and self.window.window is z and self.actual_tiled==self.next_index,
             'unexpected native tiled_decode owner or twice-called window')
        self.actual_tiled+=1
        out=fn(z)
        self.raw_return=out
        return out

    def dispatch(self,fn,*args,**kw):
        need(self.window is not None,'native spatial dispatch outside a temporal window')
        return self.window.dispatch(fn,*args,**kw)

    def decode(self,fn,z):
        need(self.window is not None,'native tile decode outside a temporal window')
        return self.window.decode(fn,z)

    def flash(self,*args,**kw):
        need(self.window is not None,'native attention outside a temporal window')
        return self.window.flash(*args,**kw)

    def blend(self,fn,a,b,blend_extent,dim):
        if self.window is not None:
            return self.window.blend(fn,a,b,blend_extent,dim)
        self.guard()
        t=self.t
        i=len(self.parts)
        need(self.streaming and 1<=i<6 and self.next_index==i+1 and self.current_raw is not None
             and self.tail is not None and self.next_tail is not None and (dim,blend_extent)==(-3,OVERLAP)
             and spatial._view(b)==spatial._view(self.current_raw[:,:,HEAD[0]:HEAD[1]]) and a.shape==self.tail.shape,
             'native temporal seam order, crop or source view changed')
        seam=dict(previous_window=i-1,window=i,overlap_frames=OVERLAP,dest_first_frame=CORE*i,passed=False)
        self.report['temporal_blends'].append(seam)
        seam['previous_tail_word_differences']=spatial._words(t,a,self.tail)
        need(seam['previous_tail_word_differences']==0,'native temporal overlap copied the wrong preceding tail')
        out=fn(a,b,blend_extent,dim)
        need(out.shape==b.shape and out.dtype==t.float32 and out.device==self.dev,'wrong native temporal blend result')
        weights=t.tensor((0.,.2,.4,.6,.8),device=self.dev,dtype=t.float32).view(1,1,OVERLAP,1,1)
        want=a*(1.-weights)+b[:,:,:OVERLAP]*weights
        seam['overlap_word_differences']=spatial._words(t,out[:,:,:OVERLAP],want)
        seam['unblended_word_differences']=spatial._words(t,out[:,:,OVERLAP:],b[:,:,OVERLAP:])
        need(seam['overlap_word_differences']==seam['unblended_word_differences']==0,'original temporal blend arithmetic or remainder differs')
        seam.update(compared_overlap_words=want.numel(),compared_remainder_words=b[:,:,OVERLAP:].numel(),passed=True)
        self.parts.append(self.quantize(out))
        self.tail,self.next_tail,self.current_raw=self.next_tail,None,None
        return out

    def verify(self,rgb):
        t=self.t
        r=self.report
        need(rgb is self.trim_rgb and rgb.shape==RGB and rgb.dtype==t.uint8 and rgb.device==self.dev and rgb.is_contiguous()
             and len(self.parts)==len(self.expected_parts)==7 and len(r['windows'])==6 and all(w['completed'] for w in r['windows'])
             and all(r[k]==1 for k in ('native_decode_base_calls','native_decode_temporal_calls','native_stream_calls','native_trim_calls','plan_calls'))
             and len(r['temporal_blends'])==5 and all(b['passed'] is True for b in r['temporal_blends']),
             'native component did not return the proved full 107-frame RGB')
        strict,clean=(sum(w[k] for w in r['windows']) for k in ('strict_sites','clean_only_sites'))
        need((strict,clean)==temporal_plan()[1:] and sum(w['actual_qualified_sites'] for w in r['windows'])==1728,
             'wrong actual whole-video attention site counts')
        r.update(qualified_sites=1728,strict_four_leg_sites=strict,clean_only_dual_reference_sites=clean)
        total,diff=0,0
        rows=r['native_uint8_writeback_parts']=[]
        for (a,b),want in zip(self.expected_parts,self.parts,strict=True):
            need(self.auth() is True,'expired before exact native RGB writeback proof')
            seen=rgb[:,:,a:b]
            need(seen.shape==want.shape and seen.dtype==want.dtype==t.uint8 and seen.device==want.device==self.dev,
                 'wrong native RGB chunk shape or device')
            bad=int((seen!=want).sum())
            rows.append(dict(first_frame=a,end_exclusive=b,checked_uint8_words=seen.numel(),different_words=bad))
            total+=seen.numel(); diff+=bad
        self.parts.clear()
        r.update(whole_checked_uint8_words=total,whole_different_uint8_words=diff)
        need(total==math.prod(RGB) and diff==0,'native 107-frame pixel order/write/trim disagrees with observed decoded pieces')
        r['frame_boundary_statistics']=_stat_frame_pairs(t,rgb)
        lo,hi=int(rgb.amin()),int(rgb.amax())
        need(0<=lo<hi<=255 and bool((rgb[:,:,0]!=rgb[:,:,-1]).any()),'degenerate native video output')
        self.r['native_rgb_output']=dict(shape=list(rgb.shape),dtype='torch.uint8',bytes=rgb.numel(),rgb_min=lo,rgb_max=hi,
                                        raw_frames_per_window=28,layout='BCTHW',fps_for_future_mux=24)


@contextmanager
def observe(model,inner,mods,w,r,*,wrapper_path):
    native=Path(mods['klvae'].__file__).resolve(strict=True)
    wrapper=Path(wrapper_path).resolve(strict=True)
    d=w.replay.d
    name=d.OMNI_PACKAGE+'.vae_temporal'
    support=importlib.import_module(name)
    original={k:_checked_method(inner,k,native) for k in STREAM_CALLS}
    denormalize=_checked_method(model,'_denormalize_latent',wrapper)
    save=vars(inner).get('_decode_temporal_streaming')
    need(isinstance(save,MethodType) and save.__self__ is inner and save.__func__ is support._decode_temporal_streaming_uint8
         and d._module_bytes(support)[1]==d.WRAPPER_SUPPORT[name],
         'missing exactly pinned wrapper-native uint8 streaming writeback')
    r['native_temporal_and_spatial_methods_restored']=False
    try:
        with ExitStack() as stack:
            def wrap(obj,n,fn,obs,prior=None):
                def call(*args,**kw):
                    return obs(fn,*args,**kw)
                setattr(obj,n,call)
                stack.callback(delattr,obj,n) if prior is None else stack.callback(setattr,obj,n,prior)
            for n,ob in (('decode_base',w.decode_base),('decode_temporal',w.decode_temporal),('_adaptive_decode',w.adaptive),
                         ('_decode_temporal_output_frame_plan',w.frame_plan),('trim_output',w.trim),('split_tiles',w.split),
                         ('_run_tile_tasks',w.dispatch),('decode',w.decode),('blend',w.blend),('tiled_decode',w.tiled)):
                wrap(inner,n,original[n],ob)
            wrap(inner,'_decode_temporal_streaming',save,w.streaming_decode,save)
            wrap(model,'_denormalize_latent',denormalize,w.denormalize)
            yield
    finally:
        r['native_temporal_and_spatial_methods_restored']=(
            all(n not in vars(inner) and getattr(inner,n)==f for n,f in original.items())
            and vars(inner).get('_decode_temporal_streaming') is save
            and '_denormalize_latent' not in vars(model) and model._denormalize_latent==denormalize)


def qualify_loaded_video(t,replay,model,mods,source,authorize,report,*,private_root):
    """Local component callback: returns actual qualified device RGB.

    Caller owns its fresh runtime/loaded component admission and FP32 residency.
    A terminal caller must bind both terminal modalities and satisfy the
    existing audio/mux gates; this does not register or admit a backend.
    """
    d=replay.d
    root=d._target(private_root,authorize)
    dev=t.device('npu:0')
    need(t.is_inference_mode_enabled() and not t.is_autocast_enabled('npu') and not t.is_autocast_enabled('cpu'),
         'C120 worker must enter with inference mode and no ambient autocast')
    tile._tensor(t,source,dev,LATENT,(t.float32,))
    need(source.is_contiguous(),'original normalized video latent must be contiguous')
    inner,dec,blocks=tile._architecture(t,replay,model,mods)
    _runtime_temporal(inner,model,mods)
    need(tile._tensors(t,(inner.post_quant_conv,dec),dev),'original decoder is not fully staged in FP32 on device')
    w=Temporal(t,replay,model,inner,dec,blocks,dev,source,authorize,report)
    original=mods['flash'].flash_attn
    report['original_flash_hook_restored']=False
    t.npu.synchronize()
    start=time.monotonic_ns()
    try:
        with observe(model,inner,mods,w,report,wrapper_path=root/'vae_decode_r124.py'), \
             d._video_fa(model,mods,w.flash),t.autocast('npu',dtype=t.float16):
            rgb=model.decode_latent(source)
        t.npu.synchronize()
        report['guarded_native_video_wall_s']=(time.monotonic_ns()-start)/1e9
        report['phase']='verify_native_107_frame_rgb'
        w.verify(rgb)
    finally:
        report['original_flash_hook_restored']=mods['flash'].flash_attn is mods['attention'].flash_attn is original
    need(authorize() is True and report['original_flash_hook_restored'] and report['native_temporal_and_spatial_methods_restored']
         and t.npu.max_memory_reserved(0)<=tile.CAP,'C120 exact decoder scope or HBM bound did not restore')
    return rgb


def private_rgb_readback(t,rgb,auth,r):
    """Canonical BCTHW SHA, 8 frames of a single channel in RAM at a time."""
    need(rgb.shape==RGB and rgb.dtype==t.uint8 and rgb.device==t.device('npu:0'),'incorrect private RGB readback schema')
    digest=hashlib.sha256()
    total=blocks=0
    for c in range(RGB[1]):
        for s in range(0,RGB[2],8):
            need(auth() is True,'expired before private local RGB readback')
            x=rgb[0,c,s:min(s+8,RGB[2])].contiguous().detach().cpu()
            need(x.device.type=='cpu' and x.dtype==t.uint8 and x.is_contiguous() and x.numel()<=8*RGB[3]*RGB[4],
                 'wrong bounded RGB staging')
            buf=memoryview(x.numpy()).cast('B')
            digest.update(buf)
            total+=len(buf); blocks+=1
            del buf,x
    need(total==math.prod(RGB),'incomplete private RGB digest')
    r.update(sha256=digest.hexdigest(),bytes=total,transient_host_blocks=blocks,stored_or_exported=False)


def attempt(t,npu,np,replay,auth,r):
    d=replay.d
    d._target(ROOT,auth)
    r['acl_precision_mode_observed']=d._runtime(t,npu)
    r['phase']='verify_original_video_weights'
    begin=time.monotonic_ns()
    roles,stamps=replay._video_identities(auth)
    r.update(video_source_objects=len(roles),original_video_weight_sha256=d.WEIGHTS['video_vae/source/model.safetensors'][1],
             release_manifest_sha256=d.ROLE_MANIFEST_SHA,weight_verification_s=(time.monotonic_ns()-begin)/1e9)
    wrapper=d._private_wrapper(ROOT)
    cpu,dev=t.device('cpu'),t.device('npu:0')
    r['phase']='load_original_decode_only_cpu'
    begin=time.monotonic_ns()
    model=wrapper.MiniMaxH3VideoVAE(str(d.MODEL/'video_vae'),device=dev,load_device=cpu,
                                    encode_only=False,decode_only=True,trust_remote_code=True).eval()
    mods=d._loaded_bundle(model,'video_vae',roles,ROOT)
    d._verify_stamps(stamps)
    fp32=d._fp32_modules(t,model,cpu)
    r.update(model_weights_loaded=True,wrapper_sha256=d.WRAPPER_SHA,cpu_load_wall_s=(time.monotonic_ns()-begin)/1e9,
             original_fp32_parameter_bytes=fp32)
    inner,dec,blocks=tile._architecture(t,replay,model,mods)
    _runtime_temporal(inner,model,mods)
    need(fp32==r['history']['original_fp32_parameter_bytes'],'original video FP32 parameter census changed')
    _,full=tile._snapshot((inner.post_quant_conv,dec))
    _,prefix=tile._snapshot(tile._prefix_modules(t,inner,dec,blocks))
    free,reserved=int(t.npu.mem_get_info(0)[0]),int(t.npu.memory_reserved(0))
    p=tile._plan(full,prefix,free,reserved)
    extra=p['conservative_additional_bytes']+TEMPORAL_HEADROOM
    r['memory_preflight']=dict(p,temporal_headroom_bytes=TEMPORAL_HEADROOM,additional_with_headroom_bytes=extra)
    need(p['planned_blocks']==36 and free>=extra and reserved+extra<=tile.CAP,
         'whole video needs all original FP32 parameters plus temporal HBM margin; no prefix fallback')
    z=fixture(np)
    r['input']=dict(shape=list(LATENT),dtype='torch.float32',seed=SEED,sha256=LATENT_SHA,window_input_sha256=list(WINDOW_SHA),
                    provenance='predeclared synthetic normalized component fixture; not terminal denoise')
    t.npu.reset_peak_memory_stats(0)
    r['phase']='stage_original_fp32_and_full_video'
    try:
        with tile._resident(t,replay,wrapper,model,inner,dec,blocks,auth,r) as n:
            need(n==36,'changed original full-window residency')
            src=t.from_numpy(z).to(dev)
            rgb=qualify_loaded_video(t,replay,model,mods,src,auth,r,private_root=ROOT)
            r['phase']='transient_native_rgb_readback'
            private_rgb_readback(t,rgb,auth,r['native_rgb_output'].setdefault('private_readback',{}))
            del rgb,src
    finally:
        d._verify_stamps(stamps)
        r['all_verified_payload_stamps_preserved']=True
    need(auth() is True and r['residency']['restored'] and d._fp32_modules(t,model,cpu)==fp32,'C120 original FP32 masters not restored')
    r['native_video_component_returned']=True


@contextmanager
def _scope(c,guards,replay,auth,r):
    d=replay.d
    save=(replay.ROOT,d.CANN_SHA)
    need(save==(pin.C70_ROOT,pin.BAD_CANN) and d.CANN_ENV==pin.CANN_ENV==c.SDK/'set_env.sh'
         and auth() is True and guards.CANN==pin.FULL_CANN==sha(c.read_small(d.CANN_ENV.resolve(strict=True),128<<10)),
         'C120 exact runtime/target guard source mismatch')
    r['scope']=dict(canonical_cann_verified=True,restored=False)
    replay.ROOT,d.CANN_SHA=ROOT,pin.FULL_CANN
    try:
        yield
    finally:
        replay.ROOT,d.CANN_SHA=save
        r['scope']['restored']=(replay.ROOT,d.CANN_SHA)==save


def _sources(c,replay,fresh_raw,old_raw,old):
    d=replay.d
    new_gate,old_gate=d._json(fresh_raw),d._json(old_raw)
    now=new_gate['sources']
    need(not os.path.lexists(ROOT/'__pycache__') and set(now)==MANIFEST
         and datetime.fromisoformat(new_gate['lease']['claimed_at'])>datetime.fromisoformat(old_gate['lease']['claimed_at']),
         'wrong fresh C120 source inventory or stale lease')
    for k,h in old.items():
        if k!='round43_cases.py':
            need(now[k]==sha(c.read_small(ROOT/k,128<<10,private=True))==h,'changed exact original C114 dependency: '+k)
    for m in (spatial,tile,fa,fa.base,fa.old,fa.old.kernel,fa.old.kernel.c79,fa.c83,pin,fa.wide,replay,replay.d,replay.c64,replay.c58,replay.plain):
        f=Path(m.__file__).resolve(strict=True)
        need(f.parent==ROOT and f.name in PINS,'non-private C120 loaded source')
    need(replay.G.live==fa.LIVE==1797 and replay.MAX_ABS==fa.ABS==2.**-9 and replay.MAX_RRMSE==fa.RRMSE==.02
         and replay.d.VIDEO_LATENT==LATENT and replay.d.FA_CALLS==1728 and replay.d.FRAMES==RGB[2], 'original full-video ABI and thresholds differ')


def main(argv=None):
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--diagnostic',required=True,action='store_true')
    ap.parse_args(argv)
    import round43_cases as cases
    import round43_guard as guards
    import run_i8_micro as c
    c.check_private_runtime_root(ROOT,__file__)
    comment=registration(cases)
    need(c.read_small(ROOT/'launcher-started',64,private=True)==(RUN+'\n').encode(),'wrong C120 fresh one-shot marker')
    c.write_new(ROOT/'attempt.json',json.dumps(dict(run_id=RUN,pid=os.getpid())).encode())
    signal.signal(signal.SIGTERM,c.stop_on_term)
    start=time.monotonic_ns()
    internal=start+(BUDGET-CLEANUP_RESERVE)*10**9
    r=dict(schema='h3.convrot.c120_video_temporal/v1',run_id=RUN,parent=PARENT,issue_comment=comment,phase='admission_and_C114',
           completed=False,disposition='REJECT_OR_INCOMPLETE',native_video_component_returned=False,full_clip=False,audio_decoded=False,
           saved_rgb=False,model_activations_exported=False,decoder_enrolled=False,model_weights_loaded=False,model_precision_approved=False,
           new_object_compiled=False,denoiser_forwards=0,wall_budget_s=BUDGET,cleanup_reserve_s=CLEANUP_RESERVE,
           timing_scope='audited original video component including dual references and declared repeat/poison sites; no production or mux time',
           precision=dict(q_keys=fa.LIVE,absolute_cap=fa.ABS,row_relative_rmse_cap=fa.RRMSE,fp32_references_per_site=2,
                          sampled_components_per_reference=768,nearest_half_floor_exemption=False,whole_four_leg_windows=list(STRICT_WINDOWS),
                          other_windows_strict_blocks=[0,35]))
    try:
        fresh=guards.verified(ROOT,'c120')
        def auth():
            return fresh() is True and time.monotonic_ns()<internal
        need(auth() is True,'unadmitted fresh C120 lease')
        replay=importlib.import_module('c70_fenced_decoder_fa')
        need(c.private_dir(C114_ROOT),'missing original C114 private receipt root')
        old_raw=c.read_small(C114_ROOT/'execution-gate.json',16<<10,private=True)
        old,r['history']=history(replay,c.read_generated(C114_ROOT/'receipt.json',256<<10,root=C114_ROOT),old_raw,c.BRIDGE_SHA)
        _sources(c,replay,c.read_small(ROOT/'execution-gate.json',16<<10,private=True),old_raw,old)
        r['source_sha256']=PINS
        h=r['history']
        r['forecast_only']=dict(c114_assumed_clean_fraction=.60,strict_equivalent_windows=(912+.60*816)/288,
                                projected_wall_s=h['c114_outside_window_s']+h['guarded_c114_window_s']*(912+.60*816)/288,
                                no_native_speedup_measured=True)
        with _scope(c,guards,replay,auth,r):
            replay._private_hf(c)
            so=c.RUNTIME/'site/sentencepiece.libs/libgomp-dcaa4144.so.1.0.0'
            need(sha(c.read_small(so,4<<20))==replay.GOMP_SHA,'wrong staged original OpenMP library')
            omp=ctypes.CDLL(str(so),mode=ctypes.RTLD_GLOBAL)
            def work(t,npu,_platform,_tik,_objdump,_lib):
                import numpy as np
                with t.inference_mode(),warnings.catch_warnings():
                    warnings.filterwarnings('error',message=r'(?is).*(fallback|fall\s*back|not.*supported).*CPU.*')
                    r['phase']='fresh_C101_native_synthetic_controls'
                    fa.synthetic(replay,t,np,auth,r.setdefault('native_C101_witness',{}))
                    attempt(t,npu,np,replay,auth,r)
            c.with_checked_runtime(r.setdefault('runtime',{}),c.SDK.resolve(strict=True),work)
            need(omp is not None and r['runtime']['process_math_modes_restored'] is True,'C120 worker math modes not restored')
        need(fresh() is True and r['scope']['restored'] is True and r['native_video_component_returned'] is True
             and (time.monotonic_ns()-start)/1e9<BUDGET,'C120 deadline/restore/completion gate')
        r.update(completed=True,disposition='AUDITED_SYNTHETIC_INPUT_107_FRAME_VIDEO_COMPONENT_ONLY',phase='full_native_107_frame_rgb_verified_and_discarded')
    except (Exception,SystemExit) as e:
        r.update(error_type=type(e).__name__,error=str(e)[:550])
        c.write_new(ROOT/'private-error.txt',traceback.format_exc().encode()[-9000:])
    r['attempt_wall_s']=(time.monotonic_ns()-start)/1e9
    raw=(json.dumps(spatial._failed_scalar_record(r),sort_keys=True,allow_nan=False,separators=(',',':'))+'\n').encode()
    need(len(raw)<256<<10,'unbounded C120 scalar receipt')
    c.write_new(ROOT/'receipt.json',raw)
    return int(not r['completed'])


if __name__=='__main__':
    raise SystemExit(main())
