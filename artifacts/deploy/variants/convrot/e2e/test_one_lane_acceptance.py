"""Synthetic *ledger fixtures only*: no real single-worker benchmark is supplied."""
from copy import deepcopy
import json
import unittest
from unittest.mock import patch

if __package__:
    from . import one_lane_acceptance as g
else:
    import one_lane_acceptance as g


def h(text): return g.sha256(str(text).encode()).hexdigest()


def request(i):
    return dict(id='request-'+str(i), inputs_sha256=h(('inputs',i)), seed=987654321+i,
                prompt_sha256=h(('prompt',i)),first_frame_sha256=h(('start',i)),last_frame_sha256=h(('end',i)))


def setup(n=44):
    p=g.template()['plan']; p['requests']=[request(i) for i in range(n)]; p['warmup']=request(n)
    p['media']['audio_samples']=142667
    p['recipe']={k:h(k) for k in g.WEIGHTS}; p['recipe']['dit_sha256']=g.DIT
    p['schedule']={k:h(k) if k.endswith('sha256') else 50 for k in g.SCHEDULE}
    p['schedule']['nfe']=49  # deliberately distinct from the requested steps
    p['quality_rubric_sha256']=h('rubric'); p['min_scores']=dict.fromkeys(g.DIMS,85)
    return p


def run(p,side,*,durations=None,outcomes=None,quality=None,gap=0):
    s=g.template()['run_skeleton']; clock='CLOCK_MONOTONIC'; worker=side+'-worker'; dev=side+'-serial123'; host=side+'-host'; boot=side+'-boot'
    s.update(side=side,plan_sha256=g.canonical_sha(p),loaded_recipe=deepcopy(p['recipe']),evidence={k:h((side,k)) for k in s['evidence']})
    cid='/'.join([host,boot,clock]); s['scope']=dict(host_id=host,boot_id=boot,clock=clock,worker_id=worker,device_id=dev,device_model=g.MODELS[side],physical_devices=[dev],workers=[worker],max_in_flight=1,tp_size=1,usp_size=1,collectives=0,other_compute_processes=0,other_active_workers=0,coverage_start_ns=0,coverage_end_ns=None)
    prev=10*g.NS; fails=oom=bad=0; s['attempts']=[]
    for j,req in enumerate([p['warmup'],*p['requests']]):
        i=j-1; dt=(durations or {}).get(i,100*g.NS); begin=prev+gap; end=begin+dt; prev=end; status=(outcomes or {}).get(i,'delivered'); qual=(quality or {}).get(i,95)
        a=dict(request=deepcopy(req),worker_id=worker,device_id=dev,clock_id=cid,submit_ns=begin,terminal_ns=end,post_count=1,cache_hits=0,outcome=status,stages=None,schedule=None,denoise_counts=None,media=None,quality=None,trace_sha256=h((side,'trace',i)))
        if status=='delivered':
            payload=h((side,'mp4',i)); d=p['schedule']; a.update(schedule=deepcopy(d),denoise_counts={'effective_forwards':d['nfe'],'int8_projection_calls':200*d['nfe'],'cpu_or_float_projection_calls':0},
                stages={k:dict(start_ns=begin+x*2+1,end_ns=begin+x*2+2,executor=dev if k!='mux' else 'host_mux',trace_sha256=h((side,i,k))) for x,k in enumerate(g.STAGES)},
                media=dict(p['media'],bytes=111111,bytes_sha256=payload,muxed_bytes=111111,muxed_sha256=payload,fetch_start_ns=begin+16,fetch_end_ns=end-1,verified_ns=end,decode_errors=0,nonzero_samples_per_channel=[140002,140001],rms_millidbfs_per_channel=[-18000,-19500],inspection_sha256=h((side,'inspect',i))))
            if j:
                a['quality']=dict(mode='blinded',bytes_sha256=payload,rubric_sha256=p['quality_rubric_sha256'],review_sha256=h((side,'review',i)),scores=dict.fromkeys(g.DIMS,qual)); bad+=qual<85
        else: fails+=1; oom+=status=='oom'
        if j: s['attempts'].append(a)
        else: s['warmup']=a
    s['scope']['coverage_end_ns']=prev; s['accounting']=dict(submitted=len(p['requests']),terminals=len(p['requests']),failures=fails,oom=oom,quality_rejects=bad,qualified=len(p['requests'])-fails-bad,window_start_ns=s['attempts'][0]['submit_ns'],window_end_ns=prev)
    return s


class SingleLane(unittest.TestCase):
    def setUp(self):
        self.p=setup(); self.pin=g.canonical_sha(self.p); self.r=run(self.p,'rtx4090'); self.c=run(self.p,'ascend910a')

    def score(self,c=None,r=None): return g.score(self.p,self.pin,self.c if c is None else c,self.r if r is None else r)

    def test_equal_and_faster_measured_scope(self):
        v=self.score(); self.assertTrue(v['accepted']); self.assertEqual(v['rate_ratio'],'1'); self.assertEqual(v['p95_ratio'],'1'); self.assertEqual(v['candidate']['qualified_per_hour'],'36'); self.assertIn('NOT authenticated',v['scope'])
        self.assertTrue(self.score(run(self.p,'ascend910a',durations={i:80*g.NS for i in range(44)}))['accepted'])

    def test_one_ns_slower_uses_exact_arithmetic(self):
        duration=10**17  # binary64 cannot distinguish 1 ns at this scale
        ref=run(self.p,'rtx4090',durations=dict.fromkeys(range(44),duration)); c=run(self.p,'ascend910a',durations=dict.fromkeys(range(44),duration+1)); self.assertEqual(set(self.score(c,ref)['reasons']),{'throughput_unmet','p95_unmet'})

    def test_matched_work_and_actual_runtime_records(self):
        changes=[('input',lambda a:a['request'].update(first_frame_sha256=h('wrong'))),('seed',lambda a:a['request'].update(seed=1)),('nfe',lambda a:a['schedule'].update(nfe=50)),('sigma',lambda a:a['schedule'].update(audio_sigma_sha256=h('wrong'))),('schedule',lambda a:a['schedule'].update(video_step_table_sha256=None)),('forward',lambda a:a['denoise_counts'].update(effective_forwards=50)),('gemm',lambda a:a['denoise_counts'].update(cpu_or_float_projection_calls=4)),('sparse',lambda a:a['denoise_counts'].update(int8_projection_calls=199*49))]
        for label,mutate in changes:
            with self.subTest(label=label),self.assertRaises(g.GateError):
                c=deepcopy(self.c); mutate(c['attempts'][0]); self.score(c)
        for field in g.WEIGHTS:
            with self.subTest(field=field),self.assertRaises(g.GateError):
                c=deepcopy(self.c); c['loaded_recipe'][field]=h('different'); self.score(c)

    def test_no_eightway_synthetic_or_wrong_card(self):
        for key,val in [('physical_devices',['npu0','npu1']),('workers',['w0','w1']),('max_in_flight',8),('device_model','Ascend910B'),('other_active_workers',7),('other_compute_processes',1),('collectives',True),('tp_size',8),('usp_size',2),('clock','CUDA_DEVICE_EVENT')]:
            with self.subTest(key=key),self.assertRaises(g.GateError):
                c=deepcopy(self.c); c['scope'][key]=val; self.score(c)
        self.c['mode']='extrapolated_from_layer';
        with self.assertRaises(g.GateError): self.score()

    def test_reject_missing_stages_boundaries_and_contention(self):
        changes=[lambda c:c['attempts'][0]['stages'].pop('encode_keyframes'),lambda c:c['attempts'][1].update(worker_id='different'),lambda c:c['attempts'][0]['stages']['decode_audio'].update(executor='cpu'),lambda c:c['attempts'][1].update(clock_id='another-domain'),lambda c:c['attempts'][0].update(terminal_ns=c['attempts'][0]['terminal_ns']-5),lambda c:c['attempts'][1].update(submit_ns=c['attempts'][0]['terminal_ns']-1),lambda c:c['warmup'].update(clock_id='unrelated'),lambda c:c['attempts'][0].update(cache_hits=1),lambda c:c['attempts'][0].update(post_count=2),lambda c:c['scope'].update(coverage_end_ns=c['attempts'][-1]['terminal_ns']-1),lambda c:c['evidence'].update(occupancy_trace_sha256='')]
        for index,mutate in enumerate(changes):
            with self.subTest(index=index),self.assertRaises(g.GateError):
                c=deepcopy(self.c); mutate(c); self.score(c)

    def test_omitting_fails_or_slow_records_cannot_pass(self):
        c=run(self.p,'ascend910a',outcomes={43:'oom'}); self.assertIn('more_oom',self.score(c)['reasons'])
        for change in [lambda c:c['accounting'].update(failures=0),lambda c:c['accounting'].update(oom=0),lambda c:c['attempts'].pop(-1),lambda c:c['attempts'].__setitem__(-1,deepcopy(c['attempts'][-2])),lambda c:c['accounting'].update(window_end_ns=c['attempts'][-2]['terminal_ns']),lambda c:c['accounting'].update(qualified=44)]:
            with self.assertRaises(g.GateError):
                m=deepcopy(c); change(m); self.score(m)
        self.p['requests'].pop(-1)
        with self.assertRaises(g.GateError): self.score()

    def test_real_window_includes_idle_time_and_nonqualified_tail(self):
        c=run(self.p,'ascend910a',gap=g.NS); v=self.score(c); self.assertIn('throughput_unmet',v['reasons']); self.assertEqual(v['p95_ratio'],'1'); self.assertEqual(v['candidate']['window_ns'],(44*100+43)*g.NS)
        bad=[41,42,43]; c=run(self.p,'ascend910a',quality=dict.fromkeys(bad,80),durations=dict.fromkeys(bad,200*g.NS)); v=self.score(c); self.assertEqual(v['candidate']['p95_ns'],200*g.NS); self.assertEqual(v['candidate']['qualified'],41); self.assertIn('p95_unmet',v['reasons']); self.assertIn('more_quality_rejects',v['reasons'])

    def test_failures_rank_after_all_verified_bytes(self):
        # 3/44 non-deliveries put nearest-rank P95 beyond all 41 finite samples.
        bad={41:'timeout',42:'oom',43:'invalid_av'}; c=run(self.p,'ascend910a',outcomes=bad,durations=dict.fromkeys(bad,20)); r=run(self.p,'rtx4090',outcomes=bad,durations=dict.fromkeys(bad,20)); v=self.score(c,r); self.assertFalse(v['accepted']); self.assertIsNone(v['p95_ratio']); self.assertEqual(v['candidate']['failures'],3)

    def test_quality_and_media_cannot_hide_behind_more_speed(self):
        c=run(self.p,'ascend910a',quality={1:94}); self.assertIn('paired_quality_regression',self.score(c)['reasons'])
        for key,val in [('audio_samples',1),('channels',1),('rms_millidbfs_per_channel',[-130000,-20000]),('nonzero_samples_per_channel',[1,0]),('verified_ns',1),('frames',106),('bytes_sha256',None),('decode_errors',1)]:
            with self.subTest(key=key),self.assertRaises(g.GateError):
                m=deepcopy(self.c); m['attempts'][2]['media'][key]=val; self.score(m)
        for key,val in [('mode','not-blinded'),('rubric_sha256',h('change')),('bytes_sha256',h('other-clip')),('scores',{'audio':99})]:
            with self.subTest(key=key),self.assertRaises(g.GateError):
                m=deepcopy(self.c); m['attempts'][2]['quality'][key]=val; self.score(m)

    def test_replayed_trace_or_truncated_download_is_rejected(self):
        for change in [lambda r:r['attempts'][1].update(trace_sha256=r['attempts'][0]['trace_sha256']),
                       lambda r:r['attempts'][0]['media'].update(bytes=100),
                       lambda r:r['attempts'][0]['media'].update(muxed_sha256=h('another artifact')),
                       lambda r:r['attempts'][0]['media'].update(fetch_end_ns=r['attempts'][0]['terminal_ns']+1),
                       lambda r:r['attempts'][0]['media'].update(fetch_start_ns=r['attempts'][0]['submit_ns'])]:
            with self.assertRaises(g.GateError):
                c=deepcopy(self.c); change(c); self.score(c)

    def test_template_and_missing_evidence_fail(self):
        x=g.template()
        with self.assertRaises(g.GateError): g.score(x['plan'],x['pinned_plan_sha256'],x['run_skeleton'],x['run_skeleton'])
        for change in [lambda m:m.pop('scope'),lambda m:m.pop('evidence'),lambda m:m.pop('warmup'),lambda m:m['evidence'].pop('clock_trace_sha256'),lambda m:m['attempts'][0].pop('quality'),lambda m:m['attempts'][0]['stages']['denoise'].pop('trace_sha256'),lambda m:m.pop('accounting')]:
            with self.assertRaises(g.GateError):
                c=deepcopy(self.c); change(c); self.score(c)
        # An invalid plan remains invalid even if the caller recomputes its hash.
        self.p['recipe']['dit_sha256']=h('other'); self.pin=g.canonical_sha(self.p)
        with self.assertRaises(g.GateError): self.score()

    def test_sample_minimum(self):
        p=setup(39); v=g.score(p,g.canonical_sha(p),run(p,'ascend910a'),run(p,'rtx4090')); self.assertIn('candidate:insufficient_qualified',v['reasons']); self.assertFalse(v['accepted'])

    def test_duplicate_input_json_refused_before_scoring(self):
        from io import StringIO
        with patch('builtins.open',return_value=StringIO('{"plan":1,"plan":2}')),patch('sys.stdout',new_callable=StringIO) as out:
            self.assertEqual(g.main(['in',self.pin,'a','b']),2); self.assertIn('duplicate JSON key',json.loads(out.getvalue())['invalid_evidence'])

    # --- Coverage closed after mutation testing found these five unguarded. ---
    # Each is a property the gate enforces but no test previously exercised.

    def test_fewer_effective_forwards_than_the_schedule_is_refused(self):
        # The existing 'forward' case only probes the too-high direction (50 vs
        # a plan nfe of 49). A count BELOW the plan nfe must be refused too.
        c=deepcopy(self.c)
        for a in c['attempts']: a['denoise_counts']['effective_forwards']=40
        with self.assertRaises(g.GateError): self.score(c)

    def test_a_different_checkpoint_is_refused_even_when_both_sides_agree(self):
        # The existing recipe case mutates the plan while the runs still carry the
        # old loaded_recipe, so it is refused for that reason instead. Rebuilding
        # both runs from the altered plan leaves only the DiT pin to catch it.
        p=setup(); p['recipe']['dit_sha256']=h('other')
        with self.assertRaises(g.GateError): g.score(p,g.canonical_sha(p),run(p,'ascend910a'),run(p,'rtx4090'))

    def test_candidate_and_reference_must_not_share_a_host(self):
        c=deepcopy(self.c); r=self.r
        c['scope']['host_id']=r['scope']['host_id']; c['scope']['boot_id']=r['scope']['boot_id']
        cid=r['scope']['host_id']+'/'+r['scope']['boot_id']+'/'+r['scope']['clock']
        for a in [c['warmup'],*c['attempts']]: a['clock_id']=cid
        with self.assertRaises(g.GateError): self.score(c)

    def test_audio_drifting_more_than_one_frame_is_refused(self):
        # The fixture's 142667 samples sit 8 off the 107*32000/24 target, far
        # inside the tolerance, so the boundary was never exercised.
        p=setup(); p['media']['audio_samples']=146800
        with self.assertRaises(g.GateError): g.score(p,g.canonical_sha(p),run(p,'ascend910a'),run(p,'rtx4090'))

    def test_dispatch_gap_above_one_second_is_refused(self):
        # The existing idle-time case uses exactly 1 s, which is inside the
        # budget; 1.5 s must be refused rather than silently accepted.
        c=run(self.p,'ascend910a',gap=1500000000)
        with self.assertRaises(g.GateError): self.score(c)

if __name__=='__main__': unittest.main()
