"""Offline *conditional* single-card FL2VA parity arithmetic; not the 8x1 gate.

Use ``python -B one_lane_acceptance.py --template`` for the deliberately
unscoreable collection skeleton. Supply a pre-run, externally frozen SHA256 of
``plan`` (canonical UTF-8 JSON, sorted keys, ASCII escapes, compact separators).
It binds the logical request order, first/last frame inputs, seeds, recipe,
quality rubric and actual sampler tables/NFE expected from the audited reference.
The primary measured bucket is 800x448/107f@24, stereo 32 kHz; RMS must be at
least -60 dBFS in each decoded channel. An invalid/silent AV is an invalid_av
failure, never a delivered success or a zero-latency sample. After the first
submission the closed-loop dispatch jitter budget is 1 s. Successful denoise
traces must report all 50 x 4 real W8A8 projections per effective forward
(effective forwards count batched calls, NOT CFG branches or tile launches).
Digests of schedules represent ordered executed values, NOT requested step count.
Collect both manifests independently, in a single boot/host monotonic_ns clock
domain per run (never subtract timestamps between hosts). Closed-loop serial
client, one POST per scheduled request, no retries. Terminal success means full
bytes retrieved, hashed and decode verified, not an HTTP job status or first
byte. Blind review is offline and excluded from the latency clock. Log ALL
submissions and all terminal results, even failures and unusable media.

Thresholds use integer/Fraction arithmetic. Non-deliveries get +infinity when
ranking all requests for nearest-rank P95 (not a fast terminal as a success).
If either resulting P95 is unbounded no finite parity is established. Per-side
rates count qualified results in first-submit through last-terminal wall time.
Quality dimensions are blinded integer grades [0,100], higher is better;
no dimension on a paired delivered clip may regress. Missing/contradictory
records raise GateError; failed thresholds return accepted=False. An evidence
hash is a reference, not authentication: review the referenced independent
logs, clocks, occupancy, AV inspection, and blinded assessments separately.
No I/O other than explicit CLI JSON files/stdout; no requests or device code.
"""
from __future__ import annotations

import argparse
from fractions import Fraction
from hashlib import sha256
import json
import math
import re

DIT = 'e889202c41dafb67b10d67b97f0d8541508036a6090af23425a5c2615d03c47a'
MODELS = {'ascend910a': 'Ascend910A', 'rtx4090': 'NVIDIA GeForce RTX 4090'}
AV = {'width':800, 'height':448, 'frames':107, 'fps_num':24, 'fps_den':1,
      'audio_hz':32000, 'channels':2, 'container':'mp4', 'video_codec':'h264'}
SCHEDULE = ('video_steps','audio_steps','nfe','video_step_table_sha256','audio_step_table_sha256',
            'video_sigma_sha256','audio_sigma_sha256','forward_sequence_sha256')
WEIGHTS = ('dit_sha256','text_encoder_sha256','video_vae_sha256','audio_vae_sha256',
           'precision_contract_sha256','sampler_config_sha256','conditioning_config_sha256')
STAGES = ('encode_text','encode_keyframes','denoise','decode_video','decode_audio','mux')
DIMS = ('first_frame','last_frame','motion','visual_fidelity','audio','av_sync')
MIN_CLIPS = 40
NS = 10**9


class GateError(ValueError):
    pass


def need(ok, name):
    if not ok:
        raise GateError(name)


def fields(x, names, label):
    need(type(x) is dict and set(x) == set(names), 'missing/unknown fields: '+label)


def canonical_sha(obj):
    return sha256(json.dumps(obj, sort_keys=True, separators=(',', ':'), ensure_ascii=True,
                             allow_nan=False).encode('utf-8')).hexdigest()


def digest(s):
    need(type(s) is str and re.fullmatch('[a-f0-9]{64}',s) and len(set(s))>1, 'missing/invalid evidence digest')


def integer(x, lo=0, hi=2**63-1):
    need(type(x) is int and lo <= x <= hi, 'integer outside contract')
    return x


def ident(x):
    need(type(x) is str and re.fullmatch('[A-Za-z0-9][A-Za-z0-9_.:/-]{0,127}',x), 'invalid identifier')
    return x


def blank(names):
    return dict.fromkeys(names)


def template():
    """Collection checklist. None, including missing telemetry, is never evidence."""
    request = blank(('id','inputs_sha256','prompt_sha256','first_frame_sha256','last_frame_sha256','seed'))
    plan = dict(schema='h3.convrot.serial_plan/v1', recipe=blank(WEIGHTS), schedule=blank(SCHEDULE),
                requested_steps=50, media=dict(AV,audio_samples=None), quality_rubric_sha256=None,
                min_scores=blank(DIMS), warmup=request.copy(), requests=[request])
    who = ('host_id','boot_id','clock','worker_id','device_id')
    execution = blank(('request','worker_id','device_id','clock_id','submit_ns','terminal_ns','post_count',
                       'cache_hits','outcome','stages','schedule','denoise_counts','media','quality','trace_sha256'))
    evidence = blank(('occupancy_trace_sha256','submissions_log_sha256','terminal_log_sha256',
                      'warm_config_sha256','clock_trace_sha256','runtime_artifacts_sha256'))
    run = dict(schema='h3.convrot.serial_run/v1', side=None, plan_sha256=None, mode='measured_full_av',
               scope=dict(blank(who), device_model=None, physical_devices=None, workers=None,
                          max_in_flight=None,tp_size=None,usp_size=None,collectives=None,other_active_workers=None,
                          other_compute_processes=None,coverage_start_ns=None,coverage_end_ns=None),
               loaded_recipe=blank(WEIGHTS), evidence=evidence, warmup=execution.copy(), attempts=[execution],
               accounting=blank(('submitted','terminals','failures','oom','quality_rejects','qualified',
                                 'window_start_ns','window_end_ns')))
    return {'plan':plan, 'pinned_plan_sha256':None, 'run_skeleton':run,
            'successful_attempt_detail':{'stages':{s:blank(('start_ns','end_ns','executor','trace_sha256')) for s in STAGES},
                'media':dict(AV,audio_samples=None,bytes=None,bytes_sha256=None,muxed_bytes=None,muxed_sha256=None,
                             fetch_start_ns=None,fetch_end_ns=None,verified_ns=None,decode_errors=None,
                             nonzero_samples_per_channel=None,rms_millidbfs_per_channel=None,inspection_sha256=None),
                'denoise_counts':blank(('effective_forwards','int8_projection_calls','cpu_or_float_projection_calls')),
                'quality':{'mode':'blinded','bytes_sha256':None,'rubric_sha256':None,'review_sha256':None,'scores':blank(DIMS)}}}


def schedule(s):
    fields(s,SCHEDULE,'observed/expected schedule')
    for k in SCHEDULE:
        if k.endswith('_sha256'): digest(s[k])
        else: integer(s[k],1,10000)


def validate_plan(p,pin):
    digest(pin); fields(p,template()['plan'],'plan')
    need(p['schema']=='h3.convrot.serial_plan/v1' and canonical_sha(p)==pin,'unsealed/mismatched plan')
    fields(p['recipe'],WEIGHTS,'frozen recipe')
    for v in p['recipe'].values(): digest(v)
    need(p['recipe']['dit_sha256']==DIT and integer(p['requested_steps'])==50,'wrong checkpoint or nominal steps')
    schedule(p['schedule']); digest(p['quality_rubric_sha256'])
    media=p['media']; fields(media,(*AV,'audio_samples'),'frozen media')
    for k,v in AV.items(): need(type(media[k]) is type(v) and media[k]==v,'wrong primary AV bucket')
    # Full synchronized audio: the frozen decoder/sample trimming convention
    # must be within one video frame and must match BOTH measured sample counts.
    need(abs(integer(media['audio_samples'],1)*24-107*32000)<=32000,'incomplete audio target')
    fields(p['min_scores'],DIMS,'quality minimums')
    for v in p['min_scores'].values(): integer(v,1,100)
    need(type(p['requests']) is list and 1<=len(p['requests'])<=100000,'no bounded request list')
    ids=set()
    for r in [p['warmup'],*p['requests']]:
        fields(r,template()['plan']['warmup'],'request'); k=ident(r['id']); need(k not in ids,'duplicate request'); ids.add(k)
        integer(r['seed'],0,2**64-1)
        for key in r:
            if key.endswith('_sha256'): digest(r[key])


def _attempt(a,req,p,scope,warm=False):
    fields(a,template()['run_skeleton']['warmup'],'attempt')
    need(a['request']==req and canonical_sha(a['request'])==canonical_sha(req),'request/config/seed order mismatch')
    need(a['worker_id']==scope['worker_id'] and a['device_id']==scope['device_id'] and
         a['clock_id']==scope['host_id']+'/'+scope['boot_id']+'/'+scope['clock'],'attempt binding mismatch')
    need(integer(a['post_count'])==1 and integer(a['cache_hits'])==0,'replay or cache hit')
    begin=integer(a['submit_ns']); end=integer(a['terminal_ns']); need(end>begin,'invalid attempt interval')
    digest(a['trace_sha256']); outcome=a['outcome']; need(outcome in ('delivered','error','oom','timeout','invalid_av'),'unknown terminal state')
    if outcome!='delivered':
        need(not warm and all(a[k] is None for k in ('media','quality','schedule','stages','denoise_counts')),'not an explicit failed attempt')
        return None,False
    schedule(a['schedule']); need(a['schedule']==p['schedule'],'actual execution schedule mismatch')
    st=a['stages']; fields(st,STAGES,'required stages')
    for k,s in st.items():
        fields(s,('start_ns','end_ns','executor','trace_sha256'),k); digest(s['trace_sha256'])
        need(begin<=integer(s['start_ns'])<integer(s['end_ns'])<=end,'stage clock or bounds')
        need(s['executor']==('host_mux' if k=='mux' else scope['device_id']),'off-device model stage')
    for first,last in [('encode_text','denoise'),('encode_keyframes','denoise'),('denoise','decode_video'),
                       ('denoise','decode_audio'),('decode_video','mux'),('decode_audio','mux')]:
        need(st[first]['end_ns']<=st[last]['start_ns'],'stage dependency order')
    m=a['media']; fields(m,template()['successful_attempt_detail']['media'],'full AV inspection')
    for k,v in p['media'].items(): need(type(m[k]) is type(v) and m[k]==v,'delivered AV mismatch')
    integer(m['bytes'],1); digest(m['bytes_sha256']); digest(m['inspection_sha256'])
    need(integer(m['muxed_bytes'],1)==m['bytes'] and m['muxed_sha256']==m['bytes_sha256'],
         'download length/digest differs from muxed artifact')
    need(st['mux']['end_ns']<=integer(m['fetch_start_ns'])<integer(m['fetch_end_ns'])<=integer(m['verified_ns'])==end
         and integer(m['decode_errors'])==0,'unverified bytes/early completion')
    ch=m['nonzero_samples_per_channel']; need(type(ch) is list and len(ch)==2,'missing decoded audio')
    for count in ch: integer(count,1,m['audio_samples'])
    levels=m['rms_millidbfs_per_channel']; need(type(levels) is list and len(levels)==2,'missing per-channel full-clip RMS')
    for level in levels: integer(level,-60000,0)
    count=a['denoise_counts']; fields(count,template()['successful_attempt_detail']['denoise_counts'],'actual scheduler/kernel trace counters')
    need(integer(count['effective_forwards'])==a['schedule']['nfe'] and
         integer(count['int8_projection_calls'])==200*a['schedule']['nfe'] and
         integer(count['cpu_or_float_projection_calls'])==0,'denoise/projection trace count mismatch')
    q=a['quality']
    if warm:
        need(q is None,'exclude warmup from blind review'); return end-begin,False
    fields(q,('mode','bytes_sha256','rubric_sha256','review_sha256','scores'),'blind quality')
    digest(q['review_sha256']); need(q['mode']=='blinded' and q['bytes_sha256']==m['bytes_sha256'] and
                                      q['rubric_sha256']==p['quality_rubric_sha256'],'unbound review')
    fields(q['scores'],DIMS,'review scores'); passed=True
    for k in DIMS:
        if integer(q['scores'][k],0,100)<p['min_scores'][k]: passed=False
    return end-begin,passed


def _side(run,p,pin,side):
    tmpl=template()['run_skeleton']; fields(run,tmpl,'run')
    need((run['schema'],run['side'],run['plan_sha256'],run['mode'])==
         (tmpl['schema'],side,pin,'measured_full_av'),'not a matched measured run')
    need(run['loaded_recipe']==p['recipe'],'loaded recipe mismatch')
    s=run['scope']; fields(s,tmpl['scope'],'isolation scope')
    for k in ('host_id','boot_id','worker_id','device_id'): ident(s[k])
    need(s['clock']=='CLOCK_MONOTONIC' and s['device_model']==MODELS[side],'wrong clock or physical model')
    need(s['physical_devices']==[s['device_id']] and s['workers']==[s['worker_id']],'not one physical card/worker')
    for k in ('max_in_flight','tp_size','usp_size'): need(integer(s[k])==1,'not isolated serial execution')
    for k in ('collectives','other_active_workers','other_compute_processes'): need(integer(s[k])==0,'contention or collectives')
    fields(run['evidence'],tmpl['evidence'],'scope evidence');
    for h in run['evidence'].values(): digest(h)
    warm=run['warmup']; _attempt(warm,p['warmup'],p,s,warm=True)
    rows=run['attempts']; need(type(rows) is list and len(rows)==len(p['requests']),'attempt ledger does not cover plan')
    prev=warm['terminal_ns']; good=bad_quality=fail=oom=0; latencies=[]; scores=[]
    # attempt trace digests refer to canonical *request-specific* trace slices,
    # not a shared log file. No reuse of a previous warm/measurement trace.
    traces={warm['trace_sha256']}
    for index,(a,req) in enumerate(zip(rows,p['requests'])):
        latency,passed=_attempt(a,req,p,s)
        need(a['trace_sha256'] not in traces,'duplicate attempt trace slice'); traces.add(a['trace_sha256'])
        need(a['submit_ns']>=prev,'overlapping or reordered requests')
        # Serial, no deliberate think-time, same load pattern. Permit only
        # bounded client dispatch jitter after the previous terminal.
        if index: need(a['submit_ns']-prev<=NS,'closed-loop dispatch gap >1s')
        prev=a['terminal_ns']; good+=passed; fail+=latency is None; oom+=a['outcome']=='oom'
        bad_quality+=latency is not None and not passed
        scores.append(None if latency is None else a['quality']['scores']); latencies.append(latency)
    start,end=rows[0]['submit_ns'],rows[-1]['terminal_ns']; counts=dict(submitted=len(rows),terminals=len(rows),
            failures=fail,oom=oom,quality_rejects=bad_quality,qualified=good,window_start_ns=start,window_end_ns=end)
    fields(run['accounting'],counts,'independent counter reconciliation')
    for k,v in counts.items(): need(integer(run['accounting'][k])==v,'counter/window mismatch: '+k)
    need(integer(s['coverage_start_ns'])<=warm['submit_ns'] and integer(s['coverage_end_ns'])>=end,'incomplete telemetry window')
    rank=(95*len(rows)+99)//100; finite=sorted(v for v in latencies if v is not None)
    return dict(counts,window_ns=end-start,p95_ns=(finite[rank-1] if rank<=len(finite) else None)),scores


def score(plan,pinned_plan_sha256,candidate,reference):
    validate_plan(plan,pinned_plan_sha256)
    c,cq=_side(candidate,plan,pinned_plan_sha256,'ascend910a'); r,rq=_side(reference,plan,pinned_plan_sha256,'rtx4090')
    need(candidate['scope']['host_id']!=reference['scope']['host_id'],'reference must be independent')
    reasons=[]
    for name,side in [('candidate',c),('reference',r)]:
        if side['qualified']<MIN_CLIPS: reasons.append(name+':insufficient_qualified')
    for key in ('failures','oom','quality_rejects'):
        if c[key]>r[key]: reasons.append('more_'+key)
    if any(a and b and any(a[k]<b[k] for k in DIMS) for a,b in zip(cq,rq)): reasons.append('paired_quality_regression')
    rate=Fraction(c['qualified']*r['window_ns'],r['qualified']*c['window_ns']) if r['qualified'] else None
    tail=Fraction(c['p95_ns'],r['p95_ns']) if c['p95_ns'] is not None and r['p95_ns'] is not None else None
    if rate is None or rate<1: reasons.append('throughput_unmet')
    if tail is None or tail>1: reasons.append('p95_unmet')
    for s in (c,r): s['qualified_per_hour']=str(Fraction(s['qualified']*3600*NS,s['window_ns']))
    return {'accepted':not reasons,'reasons':reasons,'candidate':c,'reference':r,
            'rate_ratio':None if rate is None else str(rate),'p95_ratio':None if tail is None else str(tail),
            'scope':'conditional arithmetic over submitted evidence; NOT authenticated, production approval or eight-lane parity'}


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__); parser.add_argument('--template',action='store_true'); parser.add_argument('args',nargs='*'); a=parser.parse_args(argv)
    if a.template:
        if a.args: parser.error('--template takes no files')
        print(json.dumps(template(),indent=2)); return 0
    if len(a.args)!=4: parser.error('expected PLAN.json PINNED_PLAN_SHA256 CANDIDATE.json REFERENCE.json')
    def no_duplicates(pairs):
        out={}
        for k,v in pairs:
            need(k not in out,'duplicate JSON key'); out[k]=v
        return out
    def load(path):
        with open(path,encoding='utf-8') as f: return json.load(f,object_pairs_hook=no_duplicates,parse_constant=lambda _:need(False,'nonfinite JSON'))
    try: result=score(load(a.args[0]),a.args[1],load(a.args[2]),load(a.args[3]))
    except (ValueError,TypeError,OSError,OverflowError) as exc:
        print(json.dumps({'accepted':False,'invalid_evidence':str(exc)})); return 2
    print(json.dumps(result,indent=2)); return int(not result['accepted'])


if __name__=='__main__': raise SystemExit(main())
