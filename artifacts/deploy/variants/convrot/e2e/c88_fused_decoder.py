"""C88 future-lease D64 fused first-attention diagnostic, not a decoder backend.

C83's sampled accuracy and one poison-only changed word are historical
controls, never an acceptance hash. Fresh private D64 build, original FL2VA
prefix, C58/C70/C77 controls, independent real-row gates; only then raw timing.
No devices on import, full decode, sampler, model/activation relay or enrollment.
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
import statistics
import time
import traceback
import warnings
from contextlib import contextmanager
from pathlib import Path

if __package__:
    from . import c83_wide_decoder as c83, c88_tik_decoder as kernel
else:
    import c83_wide_decoder as c83
    import c88_tik_decoder as kernel

pin = c83.pin
need, sha = c83.need, c83.sha
RUN = 'e2e20261210c88'
PARENT = 'e2e20261210c85'
ROOT = Path('/home/h3-convrot-i8-' + RUN)
C83_ROOT = Path('/home/h3-convrot-i8-e2e20261210c83')
C79_ROOT = Path('/home/h3-convrot-i8-e2e20261210c79')
C83_RECEIPT = 'c0d36ff46dd6de535e14ad2597e81cb1af8e111363adb001804c2064974fa648'
C79_RECEIPT = 'bd41602d077765db9cec3a5a6998918b6ed9c386d9034e318c6599fc63526299'
C83_SOURCE = '20d549b7791e040e60de665f9a15756782baaf0126d93f1111030fb59808bc55'
PINS = {**c83.PINS, 'c83_wide_decoder.py': C83_SOURCE, 'c79_tik_softmax.py': kernel.C79_SOFTMAX}
MANIFEST = c83.MANIFEST | {'c79_tik_softmax.py', 'c88_tik_decoder.py', 'c88_fused_decoder.py'}
BUDGET, MARGIN = 420, 550
ABS, RRMSE, SCALE = c83.ABS, c83.RRMSE, c83.SCALE
H, N, LIVE, D = kernel.H, kernel.N, kernel.LIVE, kernel.D
WORDS = H*LIVE*D
LEGS = ('clean', 'clean_duplicate', 'poison_tail', 'restored')
LSE_TOL = (.002, .002)  # C79 auxiliary LSE gate, not an output tolerance


def registration(cases):
    need('c88' in cases.CASES, 'C88 source-only: fresh C85/Issue registration absent')
    files = tuple(cases.files('c88'))
    comment = cases.comment('c88')
    need(cases.CASES['c88'][:3] == ('c88_fused_decoder',BUDGET,MARGIN) and cases.parent('c88') == PARENT
         and len(files) == len(MANIFEST) and set(files) == MANIFEST
         and re.fullmatch('[1-9][0-9]{0,15}',comment) is not None
         and comment not in (cases.COMMENT,'7582343517','7582428427',c83.C77_COMMENT),
         'missing fresh C88/C85 source manifest/Issue registration')
    need(comment not in {cases.comment(key) for key in cases.CASES if key!='c88'},
         'C88 requires its own fresh Issue comment')
    return comment


def historical(replay, c79_raw, c83_raw, artifact, prior, c77):
    need(sha(c79_raw) == C79_RECEIPT and sha(c83_raw) == C83_RECEIPT, 'changed pinned C79/C83 receipts')
    r79, r83 = (replay.d._json(raw) for raw in (c79_raw,c83_raw))
    a = r79['artifact']
    s = a['pins']
    need(r79['run_id'] == 'e2e20261210c79' and r79['completed'] is r79['independent_oracle_passed'] is True
         and r79['device_scope'] == 'Ascend910A/physical0' and r79['disposition'] == 'KEEP_PRIVATE_PRIMARY_FA_DIAGNOSTIC'
         and r79['full_clip'] is False and r79['cases']['block0_real_projection_fixture']['candidate']['passed'] is True
         and a['kernel_geometry'] == [1,56,12992,128,64,112] and a['key_seq_limit'] == 12990
         and a['abi'] == list(kernel.ABI) and a['input_domain']['score_abs_bound'] == kernel.SCORE_LIMIT
         and s['softmax_module_sha256'] == kernel.C79_SOFTMAX and s['private_forward_sha256'] == kernel.C79_PATCHED_FWD
         and s['private_rec_sha256'] == kernel.C75_PATCHED_REC
         and all(s[k] == kernel.PINS[k+'.py'] for k in ('attention','constants','flash_attention_fwd','tik_ops_utils')),
         'C79 D128 is not the verified source precedent')
    q = r83['actual_first_attention']
    variants = q['candidate_runs']
    need(r83['run_id'] == 'e2e20261210c83' and r83['issue_comment'] == '7582428427'
         and r83['phase'] == 'validate_actual_first_attention' and r83['completed'] is False
         and r83['error'] == 'C83 wide candidate rejected: unchanged absolute/RRMSE or full-word replay gate'
         and r83['model_weights_loaded'] is r83['prefix_restored_to_cpu'] is True and r83['decoder_enrolled'] is False
         and r83['full_clip'] is r83['new_object_compiled'] is r83['model_activations_exported'] is False
         and r83['fa_kernel_pins'] is None and r83['source_sha256'] == c83.PINS and r83['c77_rejected_control'] == c77
         and r83['c83_process_local_scope']['restored'] is True and r83['runtime']['process_math_modes_restored'] is True
         and r83['c83_process_local_scope']['after'] == pin.FULL_CANN
         and r83['same_object'] == dict(artifact,registered_from_sealed_bytes=True)
         and r83['tile']['normalized_input_sha256'] == replay.LATENT_SHA and r83['wrapper_sha256'] == replay.d.WRAPPER_SHA
         and r83['original_video_weight_sha256'] == replay.d.WEIGHTS['video_vae/source/model.safetensors'][1]
         and q['anchors'] == [list(x) for x in replay.ANCHORS] and q['valid_keys'] == LIVE
         and q['candidate_checks_complete'] is True and q['sampled_attention_passed'] is False
         and set(variants) == {'clean','poison_tail','restored'}, 'C83 original/model or failed-repeat evidence differs')
    for mode, row in variants.items():
        need(row['query_rows'] == H*LIVE and row['full_live_half_word_differences_vs_clean'] == (1 if mode=='poison_tail' else 0)
             and all(row[k]['abs_violations'] == row[k]['nearest_half_floor_above_cap'] == 0
                     and row[k]['absolute_limit'] == ABS and row[k]['relative_rmse_limit'] == RRMSE
                     and row[k]['sampled_components'] == 768 and row[k]['passed'] is True
                     for k in ('strict_c77_metrics','independent_tree_metrics')), 'missing precise C83 one-word differential')
    pin._check_synthetic(replay,r83,prior)
    return dict(c79_receipt_sha256=C79_RECEIPT,c79_shape_only_precedent=True,c83_receipt_sha256=C83_RECEIPT,
                c83_poison_changed_words=1,c83_checked_live_words=WORDS,c83_clean_abs=variants['clean']['strict_c77_metrics']['max_abs'],
                c83_nearest_half_floor=variants['clean']['strict_c77_metrics']['floor_max_abs'],
                c77_published_abs=c77['max_abs'],c83_original_abs=q['original_fenced_clean']['strict_c77_metrics']['max_abs'])


class RawD64:
    """Five disjoint ND flats and fenced raw TBE; one stream, one worker."""
    def __init__(self, replay, t, npu, lib, handle, auth, *, sentinel):
        self.replay,self.t,self.npu,self.lib,self.handle,self.auth = replay,t,npu,lib,handle,auth
        self.dev = t.device('npu:0')
        self.stream = int(t.npu.current_stream().npu_stream)
        self.s = replay.plain.PlainScratch.allocate(t,npu,replay.G)
        self.desc = self.s.prove(t,npu)
        self.scaled = t.empty((H*N*D,),device=self.dev,dtype=t.float16).view(1,H,N,D)
        self.sentinel = sentinel
        self.prepared = False
        self._check()

    def _check(self):
        t = self.t
        need(self.auth() is True and self.handle and self.stream > 0 and t.npu.current_device() == 0
             and int(t.npu.current_stream().npu_stream) == self.stream and not t.is_autocast_enabled('npu')
             and t.is_inference_mode_enabled() and t.npu.is_jit_compile_false()
             and not t.npu.matmul.allow_hf32 and not t.npu.conv.allow_hf32, 'expired or changed C88 native stream/math mode')

    def prepare(self, qkv, row):
        t, g, c64 = self.t, self.replay.G, self.replay.c64
        self.prepared = False
        self._check()
        need(len(qkv) == 3 and all(x.device == self.dev and x.dtype == t.float16 and tuple(x.shape) == g.shape
                                   and x.is_contiguous() and not x.requires_grad and bool(t.isfinite(x).all()) for x in qkv),
             'nonfinite/changed C88 physical Half inputs')
        t.mul(qkv[0],SCALE,out=self.scaled)
        a = float(self.scaled.abs().amax())
        b = float(qkv[1][:,:,:LIVE].abs().amax())
        domain = row['score_domain'] = dict(max_abs_scaled_q=a,max_abs_live_k=b,dot_abs_bound=a*b*D,limit=kernel.SCORE_LIMIT)
        # Guard all Q rows, including padded queries. Masked K is finite and
        # goes through wide QK only, then is overwritten before any Half cast.
        need(all(math.isfinite(x) for x in domain.values()) and a*b*D <= kernel.SCORE_LIMIT,
             'input outside C79 Half-shift estimation domain')
        for name,x in zip(('q','k','v'),(self.scaled,qkv[1],qkv[2]),strict=True):
            self.s.bases[name].fill_(c64.SENTINELS[name] if self.sentinel else 0.)
            c64.copy_to_nz(x,self.s.views[name],g)
        self.prime_output()
        self.sync()
        need(self.s.prove(t,self.npu) == self.desc,'prepared physical packet changed')
        self.prepared = True

    def prime_output(self):
        for name in ('o','l'):
            self.s.bases[name].fill_(self.replay.c64.SENTINELS[name])

    def sync(self):
        return self.replay.c64._drain_torch_and_raw(self.t,self.lib,self.stream)

    def raw(self, row, *, prepacked_timing=False):
        self._check()
        need(self.prepared and self.s.prove(self.t,self.npu) == self.desc,'missing prepared five-GM proof')
        ptr = ctypes.c_void_p(self.stream)
        expected = (self.handle,kernel.SYMBOL.encode('ascii'),kernel.CORES,*(self.s.bases[k].data_ptr() for k in self.replay.plain.NAMES))
        # Importantly, the Torch fence follows packing/sentinel stores, and
        # the raw ACL fence follows enqueue yet precedes all output consumers.
        pre = self.sync()
        start = time.monotonic_ns()
        rc = self.lib.fa910a_launch(*expected,ptr)
        row['launch_rc'] = rc
        need(rc == 0,'C88 raw launch refused')
        post = self.replay.c64._stream_sync(self.lib,self.stream)
        elapsed = (time.monotonic_ns()-start)/1e9
        row.update(pre_torch_fence=True,pre_acl_sync_rc=pre,post_acl_sync_rc=post)
        self._check()
        if prepacked_timing:
            need(math.isfinite(elapsed) and elapsed > 0,'invalid native raw timing')
            return elapsed

    def unpack(self):
        t,c64 = self.t,self.replay.c64
        out = c64.torch_unpack(self.s.views['o'],self.replay.G)
        t.npu.synchronize()
        c64._extent_check(t,out,self.dev)
        need(out.data_ptr() != self.s.bases['o'].data_ptr(),'unpacked O aliases GM')
        return out


def _physical_row(view,h,i):
    """Independent NZ [block_d,block_seq,inner_seq,inner_d] row indexing."""
    return view[0,h,:,i//16,i%16,:].contiguous().view(D)


def _check_tail(t, nz, x):
    """Enumerate each physical row block once, including a clipped first block."""
    counts = []
    words = 0
    for block in range(LIVE//16,N//16):
        lo, hi = max(LIVE,16*block), 16*(block+1)
        for j in range(D//16):
            got = nz[0,:,j,block,lo%16:lo%16+hi-lo,:]
            expected = x[0,:,lo:hi,16*j:16*(j+1)]
            need(got.shape==expected.shape==(H,hi-lo,16),'wrong tail cell extent')
            counts.append((c83._bits(t,got)!=c83._bits(t,expected)).sum())
            words += got.numel()
    need(words==H*(N-LIVE)*D==251904,'incomplete NZ tail audit')
    return words,int(t.stack(counts).sum())


def _actual_pre(runner, qkv, row):
    t,c64 = runner.t,runner.replay.c64
    need(all(bool((runner.s.bases[n] == c64.SENTINELS[n]).all()) for n in ('o','l')), 'real prefix O/L prelaunch sentinels missing')
    rr = row['on_device_nz_checks'] = {}
    samples = tuple(runner.replay.ANCHORS) + ((0,LIVE),(H-1,LIVE+1),(H-1,N-1))
    for name,x in zip(('q','k','v'),(runner.scaled,qkv[1],qkv[2]),strict=True):
        nz = runner.s.views[name]
        # Independent Half Q scale on logical anchors only, in addition to
        # observing all tail words directly in NZ with tensor comparisons.
        expected = t.stack([((qkv[0][0,h,i]*SCALE) if name=='q' else x[0,h,i]) for h,i in samples])
        physical = t.stack([_physical_row(nz,h,i) for h,i in samples])
        selected_diff = int((c83._bits(t,expected)!=c83._bits(t,physical)).sum())
        # Independently audit all 251,904 invalid-tail words per input; only
        # two scalar difference counts leave the device, never the words.
        tail_words, tail_diff = _check_tail(t,nz,x)
        rr[name] = dict(anchor_words=len(samples)*D,anchor_differences=selected_diff,
                        checked_tail_words=tail_words,tail_word_differences=tail_diff)
        need(selected_diff == tail_diff == 0, 'real prefix preparation differs from NZ layout: '+name)


def _coverage(runner, out, row):
    t,c64 = runner.t,runner.replay.c64
    ell = runner.s.views['l']
    raw_o = runner.s.bases['o']
    live = out[:,:,:LIVE]
    row['coverage'] = dict(allocated_half_words=out.numel(),live_half_words=live.numel(),allocated_lse_words=ell.numel(),
                           finite=bool(t.isfinite(out).all()) and bool(t.isfinite(raw_o).all()) and bool(t.isfinite(ell).all()),
                           o_sentinel_words=int((raw_o==c64.SENTINELS['o']).sum()),
                           lse_sentinel_words=int((ell==c64.SENTINELS['l']).sum()),live_nonzero=bool((live!=0).any()))
    p=row['coverage']
    need(p['finite'] and p['live_nonzero'] and p['o_sentinel_words'] == p['lse_sentinel_words'] == 0
         and p['live_half_words'] == WORDS, 'candidate O/L not complete and finite')
    return live, ell


def _fixture_lse(np, replay, case):
    g = replay.G
    score = np.where(replay.c58._signs(np,g,g.rows),1.,-1.)
    if case == 'uniform':
        return np.full((g.heads,g.rows),math.log(g.live),dtype=np.float64)
    score[:,g.live:] = 0.  # q is zero for allocated padded queries
    if case == 'two_population':
        a = g.live//2
        return np.log(a*np.exp(score)+(g.live-a)*np.exp(-score))
    return np.log(g.live-1+np.exp(10*score))


def synthetic(replay,t,npu,np,lib,handle,auth,rows):
    c64,c58 = replay.c64,replay.c58
    names = ('uniform','two_population','boundary','boundary_clean_duplicate','boundary_neutral','poison_tail','boundary_repeat')
    need(tuple(n for n in names if n!='boundary_clean_duplicate') == c58.CASES, 'original six analytic fixtures changed')
    read = c64.PhysicalRead(np,lib)
    previous = None
    physical_extent_sets = []
    runners = []  # first allocation must remain live until the second is audited
    for i in (0,1):
        runner = RawD64(replay,t,npu,lib,handle,auth,sentinel=bool(i))
        address = {x.data_ptr() for x in runner.s.bases.values()}
        need(len(address)==5 and not any(address & older for older in physical_extent_sets),'candidate scratch allocations were not distinct')
        physical_extent_sets.append(address)
        runners.append(runner)
        passes = rows[str(i)] = dict(gm=runner.desc,cases={},passed=False)
        boundary = None
        for case in names:
            fixture = 'boundary' if case=='boundary_clean_duplicate' else case
            host = c58.fixture(np,fixture)
            qkv = tuple(t.from_numpy(x).to(runner.dev) for x in host)
            rr = passes['cases'][case] = dict(physical_prelaunch={},operand_sha256=c64._fixture_sha(host))
            runner.prepare(qkv,rr)
            c64.audit_before_raw(np,host,runner.s.views,runner.desc,read,proof=rr['physical_prelaunch'])
            runner.raw(rr)
            out = runner.unpack()
            _coverage(runner,out,rr)
            wrapped, raw, check = c64._read_outputs(np,t,lib,runner.stream,runner.s.views,runner.desc,read,out)
            rr.update(check)
            need(rr['raw_to_reported_word_differences']==0 and c64._prelaunch_valid(rr['physical_prelaunch']),
                 'candidate synthetic physical GM proof mismatch')
            live = c58.inspect_output(np,fixture,raw,rr)
            if case == 'boundary':
                boundary = live.copy(), rr['raw_l']['sha256']
            elif case == 'boundary_neutral':
                v = rr['boundary_effect'] = c58.boundary_effect(np,boundary[0],live)
                need(v['positive_query_min_abs_delta']>=.65 and v['negative_query_max_abs_delta']<=2*ABS,'last valid key lost')
            elif case in ('boundary_clean_duplicate','poison_tail','boundary_repeat'):
                rr['live_word_differences_vs_boundary'] = c64._word_diff(np,boundary[0],live)
                rr['lse_exact_vs_boundary'] = rr['raw_l']['sha256']==boundary[1]
                need(rr['live_word_differences_vs_boundary']==0 and rr['lse_exact_vs_boundary'],
                     'candidate synthetic clean duplicate/poison/repeat drift')
            expected_lse = _fixture_lse(np,replay,fixture)
            actual_lse = read(runner.s.views['l'],runner.desc['l'])[0]
            diff = np.abs(actual_lse-expected_lse)
            rr['lse_max_abs_error']=float(diff.max())
            need(np.isfinite(diff).all() and (diff <= LSE_TOL[0]+LSE_TOL[1]*abs(expected_lse)).all(),'full synthetic LSE mismatched')
            rr['passed'] = True
            del wrapped,raw,live,out,actual_lse,host,qkv
        if previous is not None:
            for name in names:
                a,b = previous['cases'][name],passes['cases'][name]
                need(all(a[k]['sha256'] == b[k]['sha256'] for k in ('raw_o','raw_l')) and a['operand_sha256'] == b['operand_sha256'],
                     'fresh candidate flat scratch changed synthetic words')
        passes['passed']=True
        previous=passes
    need(len({x.stream for x in runners})==1,'candidate scratch reallocated onto a different stream')
    return runners[1]


def _lse_references(t,q,k,anchors):
    out = []
    for h,i in anchors:
        scores = c83.tree(t,k[0,h,:LIVE].float()*(q[0,h,i]*SCALE).float(),1)
        m = scores.max()
        out.append(m+c83.tree(t,(scores-m).exp(),0).log())
    return t.stack(out)


def _bits_compare(t,out,ell,first):
    live = c83._bits(t,out[:,:,:LIVE])
    lse = ell.contiguous().view(t.int32)
    if first is None:
        return (live.clone(),lse.clone()),(0,0)
    return first,(int((live!=first[0]).sum()),int((lse!=first[1]).sum()))


def _score_actual(replay,t,runner,out,ell,anchors,refs,floors,lse_ref,row):
    selected = c83._sample(t,out,anchors)
    raw = t.stack([_physical_row(runner.s.views['o'],h,i) for h,i in anchors])
    row['nz_to_nd_sample_differences'] = int((c83._bits(t,selected)!=c83._bits(t,raw)).sum())
    need(row['nz_to_nd_sample_differences']==0,'actual packed O differs from unpack')
    row['strict_c77_metrics'] = c83.metrics(t,replay,selected,refs[0],floors[0])
    row['independent_tree_metrics'] = c83.metrics(t,replay,selected,refs[1],floors[1])
    diff = (t.stack([ell[0,h,i] for h,i in anchors])-lse_ref).abs()
    row.update(lse_max_abs=float(diff.max()),lse_sample_violations=int((diff>(LSE_TOL[0]+LSE_TOL[1]*lse_ref.abs())).sum()))


def _timed_clean(runner, first):
    samples = []
    for _ in range(3):
        runner.prime_output()  # raw() checks completion before its clock
        tick = {}
        elapsed = runner.raw(tick,prepacked_timing=True)
        out = runner.unpack()
        _,ell = _coverage(runner,out,tick)
        _,(o,l) = _bits_compare(runner.t,out,ell,first)
        need(o==l==0,'new clean timing call changed O/L words')
        samples.append(elapsed)
    return dict(samples_s=samples,median_s=statistics.median(samples),
                scope='3 prepacked clean raw enqueue+post-ACL stream sync wall samples; no packing/verification, model latency, or speedup proof')


def actual(replay,t,control,runner,q,k,v,r,history):
    pq,pk,pv = qkv = replay._padded(t,q,k,v,runner.dev)
    anchors = replay.ANCHORS
    vec = replay.vector_reference(t,*qkv)
    fixed = c83.tree_reference(t,*qkv,anchors,LIVE)
    repeat = c83.tree_reference(t,*qkv,anchors,LIVE)
    lse_ref = _lse_references(t,pq,pk,anchors)
    diff = (fixed-vec).abs()
    r.update(checked_live_half_words=WORDS,valid_keys=LIVE,anchors=anchors,absolute_limit=ABS,relative_rmse_limit=RRMSE,
             sampled_attention_passed=False,reference=dict(agreement_max_abs=float(diff.max()),
             tree_repeat_exact=bool(t.equal(fixed.view(t.int32),repeat.view(t.int32))),
             tree_vs_vector_violations=int((diff>(c83.REF_ABS+c83.REF_REL*vec.abs())).sum())))
    need(bool(t.isfinite(fixed).all()) and bool(t.isfinite(lse_ref).all()) and r['reference']['tree_repeat_exact']
         and r['reference']['tree_vs_vector_violations']==0,'independent real full-key FP32 oracles did not agree')
    floors = (c83.half_floor(t,vec),c83.half_floor(t,fixed))
    hist = r['same_worker_fenced_original_control'] = {}
    old = control.run(qkv,hist)
    need(hist['fence_trace']==pin.FENCE and bool(t.isfinite(old).all()) and bool(t.isfinite(control.scratch.views['l']).all())
         and bool((old[:,:,:LIVE]!=0).any()) and not bool((old==replay.c64.SENTINELS['o']).any())
         and not bool((control.scratch.views['l']==replay.c64.SENTINELS['l']).any()),
         'original C77/C83 control did not complete its O/L writeback')
    m = hist['strict_original'] = c83.metrics(t,replay,c83._sample(t,old,anchors),vec,floors[0])
    need(m['passed'] is False and m['max_abs']>ABS
         and all(abs(m['max_abs']-history[k]) <= (c83.REF_ABS+c83.REF_REL*history[k])
                 for k in ('c77_published_abs','c83_original_abs')),'C77/C83 original failure did not reappear')
    del old
    r['nearest_half_grid_exemptions'] = False
    r['legs'] = legs = {}
    first = None
    for mode in LEGS:
        if mode == 'poison_tail':
            pk[:,:,LIVE:].fill_(32.); pk[:,:,LIVE+1::2].fill_(-32.); pk[:,:,LIVE,0].fill_(48.)
            pv[:,:,LIVE:].fill_(-3.); pv[:,:,LIVE+1::2].fill_(3.)
            need(bool((pk[:,:,LIVE,0]==48.).all()) and bool((pv[:,:,LIVE]==-3.).all()),'poison invalid columns not materialized')
        elif mode == 'restored':
            pk[:,:,LIVE:].zero_(); pv[:,:,LIVE:].zero_()
        if mode != 'poison_tail':
            need(not bool((pk[:,:,LIVE:]!=0).any()) and not bool((pv[:,:,LIVE:]!=0).any()),'clean/restored keys or values not zero in tail')
        row = legs[mode] = {}
        runner.prepare(qkv,row)
        _actual_pre(runner,qkv,row)
        runner.raw(row)
        out = runner.unpack()
        live,ell = _coverage(runner,out,row)
        _score_actual(replay,t,runner,out,ell,anchors,(vec,fixed),floors,lse_ref,row)
        first,(o,l) = _bits_compare(t,out,ell,first)
        row.update(full_live_half_word_differences_vs_clean=o,full_lse_word_differences_vs_clean=l)
        row['passed'] = (row['strict_c77_metrics']['passed'] and row['independent_tree_metrics']['passed']
                         and row['lse_sample_violations']==0 and o==l==0)
        del live,out,ell
    need(all(r['legs'][name]['passed'] is True for name in LEGS),'C88 unchanged oracle, poison, or clean/repeat word gate failed')
    r['sampled_attention_passed'] = True
    return first  # worker-local words: do not put these into the report


@contextmanager
def native_scope(c,guards,replay,auth,comment,callback,r):
    d = replay.d
    saved = (replay.ROOT,d.CANN_SHA,replay._actual_attention)
    need(saved[:2]==(pin.C70_ROOT,pin.BAD_CANN) and d.CANN_ENV==pin.CANN_ENV==c.SDK/'set_env.sh','C77 original scoped guard changed')
    def check():
        need(auth() is True and guards.CANN==pin.FULL_CANN,'C88 lease/CANN gate absent')
        g = d._json(c.read_small(ROOT/'execution-gate.json',16<<10,private=True))
        need((g['run_id'],g['scope'],g['start_comment'],g['lease']['note'],g['cann_env_sha256'])==
             (RUN,'convrot_ts58_card0_c88','https://github.com/lvyufeng/h3-910a/issues/30#issuecomment-'+comment,'#30:'+PARENT,pin.FULL_CANN)
             and sha(c.read_small(d.CANN_ENV.resolve(strict=True),128<<10))==pin.FULL_CANN,'C88 handoff/fresh CANN byte identity changed')
    check()
    r['scope'] = dict(cann_sha256=pin.FULL_CANN,original_decoder_target_check_preserved=True,restored=False)
    replay.ROOT,d.CANN_SHA,replay._actual_attention = ROOT,pin.FULL_CANN,callback
    try:
        yield
        check()
    finally:
        replay.ROOT,d.CANN_SHA,replay._actual_attention = saved
        r['scope']['restored'] = (replay.ROOT,d.CANN_SHA,replay._actual_attention)==saved


def _sources(c):
    need(not os.path.lexists(ROOT/'__pycache__'),'C88 fresh source worker required')
    for name,digest in PINS.items():
        need(sha(c.read_small(ROOT/name,128<<10,private=True))==digest,'changed frozen source: '+name)
    replay = importlib.import_module('c70_fenced_decoder_fa')
    for m in (c83,kernel,kernel.c79,pin,replay,replay.d,replay.c64,replay.c58,replay.plain,c83.wide):
        f=Path(m.__file__).resolve(strict=True)
        need(f.parent==ROOT and f.name in MANIFEST,'loaded outside private manifest: '+f.name)
    need((replay.G.heads,replay.G.rows,replay.G.live,replay.G.dim,replay.MAX_ABS,replay.MAX_RRMSE,replay.SCALE)==
         (H,N,LIVE,D,ABS,RRMSE,SCALE) and replay.d._target.__globals__ is replay.d.__dict__
         and replay.measure.__globals__ is replay.__dict__,'original C77 geometry or runtime operator changed')
    return replay


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--diagnostic',action='store_true',required=True)
    p.parse_args(argv)
    import round43_cases as cases
    import round43_guard as guards
    import run_i8_micro as c
    c.check_private_runtime_root(ROOT,__file__)
    comment=registration(cases)
    need(c.read_small(ROOT/'launcher-started',64,private=True)==(RUN+'\n').encode(),'wrong C88 one-shot marker')
    c.write_new(ROOT/'attempt.json',json.dumps(dict(run_id=RUN,pid=os.getpid())).encode())
    signal.signal(signal.SIGTERM,c.stop_on_term)
    r=dict(schema='h3.convrot.c88_fused_decoder/v1',run_id=RUN,parent=PARENT,issue_comment=comment,phase='lease_gate',
           completed=False,disposition='NOT_BUILT',full_clip=False,denoiser_forwards=0,decoder_enrolled=False,
           model_precision_approved=False,model_activations_exported=False,model_weights_loaded=False,
           artifact=None,fa_kernel_pins=None,wall_budget_s=BUDGET)
    start=time.monotonic_ns()
    try:
        auth=guards.verified(ROOT,'c88')
        need(auth() is True,'C88 lease is not live')
        r['phase']='verify_prior_and_frozen_sources'
        replay=_sources(c)
        def old(root):
            return c.read_generated(root/'receipt.json',128<<10,root=root)
        artifact,prior=replay.prior_control(old(pin.C64_ROOT))
        c70=pin.rejected_control(replay,old(pin.C70_ROOT),artifact,prior)
        c77=c83.c77_control(replay,old(c83.C77_ROOT),artifact,prior,c70)
        control=r['historical_controls']=historical(replay,old(C79_ROOT),old(C83_ROOT),artifact,prior,c77)
        r['source_sha256']=PINS
        runners=[]
        pristine=[]
        def callback(t,prior_runner,q,k,v,row):
            need(len(runners)==1 and not pristine and r['candidate_synthetic_passed'] is True,
                 'candidate synthetic/one-prefix gate not completed')
            need(prior_runner.stream==runners[0].stream,'original/candidate worker stream differs')
            pristine.append(actual(replay,t,prior_runner,runners[0],q,k,v,row,control))
        with native_scope(c,guards,replay,auth,comment,callback,r):
            replay._private_hf(c)
            so=c.RUNTIME/'site/sentencepiece.libs/libgomp-dcaa4144.so.1.0.0'
            need(sha(c.read_small(so,4<<20))==replay.GOMP_SHA,'runtime OpenMP identity changed')
            omp=ctypes.CDLL(str(so),mode=ctypes.RTLD_GLOBAL)
            def work(t,npu,p,k,l,lib):
                import numpy as np
                need(t.npu.mem_get_info(0)[0]>=1<<30,'insufficient C88 HBM headroom')
                r['phase']='private_d64_tik_build'
                build=r['candidate_build']={}
                obj,proof=kernel.build(c,lib,ROOT,auth,replay.d._json,build)
                need(proof['object_sha256'] not in (artifact['object_sha256'],'75c505d4154c96153771fa581d6b93461fd2ee8d08fb9fece2b5939929cd06a1'),
                     'D64 candidate reused a known baseline or D128 object')
                r['disposition']='UNRESOLVED'
                with c.sealed_kernel_object(obj) as (_,path),t.inference_mode(),warnings.catch_warnings():
                    warnings.filterwarnings('error',message=r'(?is).*(fall\s*back|fallback|not.*supported).*CPU.*')
                    need(auth() is True,'expired before C88 native registration')
                    handle=lib.fa910a_register(os.fsencode(path),kernel.SYMBOL.encode('ascii'))
                    need(handle,'C88 candidate sealed binary registration failed')
                    build['registered_from_sealed_bytes']=True
                    r['phase']='candidate_full_geometry_synthetic_twice'
                    rr=r['candidate_synthetic']={}
                    t.npu.reset_peak_memory_stats(0)
                    runners.append(synthetic(replay,t,npu,np,lib,handle,auth,rr))
                    r['candidate_synthetic_memory'] = dict(peak_reserved_bytes=t.npu.max_memory_reserved(0),
                                                           peak_allocated_bytes=t.npu.max_memory_allocated(0))
                    need(r['candidate_synthetic_memory']['peak_reserved_bytes'] <= replay.MAX_HBM,
                         'candidate synthetic HBM cap exceeded')
                    r['candidate_synthetic_passed']=True
                    try:
                        replay.measure(t,npu,lib,c,auth,r,artifact,prior)
                        pin._check_synthetic(replay,r,prior)
                        need(len(pristine)==1 and r['first_decoder_attention_passed'] is True
                             and r['decode_stopped_before_attention_return'] is True and r['original_hook_restored'] is True
                             and r['prefix_restored_to_cpu'] is True and r['original_attention_entries']==1,
                             'missing original block prefix/restoration evidence')
                        r['phase']='three_clean_raw_timings'
                        timing = _timed_clean(runners[0],pristine[0])
                        need(t.npu.max_memory_reserved(0)<=replay.MAX_HBM and auth() is True,'timing memory/lease cap')
                        r['actual_first_attention']['timing'] = timing
                    finally:
                        pristine.clear()
                        runners.clear()
            c.with_checked_runtime(r.setdefault('runtime',{}),c.SDK.resolve(strict=True),work)
            need(omp is not None and r['runtime']['process_math_modes_restored'] is True,'C88 native modes not restored')
        need(auth() is True and r['scope']['restored'] is True and (time.monotonic_ns()-start)/1e9<BUDGET,'C88 expiry or private restoration')
        r.update(completed=True,disposition='PASS_SAMPLED_FIRST_ATTENTION_ONLY',phase='sampled_first_attention_only')
    except (Exception,SystemExit) as e:
        r.update(error_type=type(e).__name__,error=str(e)[:550])
        if r.get('candidate_build',{}).get('build_cce_returned') is True:
            r['disposition']='UNRESOLVED'
        c.write_new(ROOT/'private-error.txt',traceback.format_exc().encode()[-9000:])
    r['attempt_wall_s']=(time.monotonic_ns()-start)/1e9
    result=(json.dumps(r,sort_keys=True,allow_nan=False,indent=2)+'\n').encode()
    need(len(result)<256<<10,'unbounded C88 diagnostic receipt')
    c.write_new(ROOT/'receipt.json',result)
    return int(not r['completed'])


if __name__=='__main__':
    raise SystemExit(main())
