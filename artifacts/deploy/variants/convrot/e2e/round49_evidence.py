"""Reconcile C100/C102 diagnostics, not generated clips or timed requests.

Only use original bytes with independently read-back SHA. A full first-pass
return can coexist with a failed repeat; distinguish numerical validation from
whether the worker recorded a result at all. No imports of model code or I/O.
"""
import hashlib
import json
import math


def need(ok, msg):
    if not ok:
        raise ValueError(msg)


def original(raw, sha):
    need(hashlib.sha256(raw).hexdigest() == sha, 'receipt bytes do not match independent digest')
    return json.loads(raw)


def summarize_tail(r, negative):
    need(r['run_id'] == 'e2e20261210c100' and not any(r[k] for k in ('full_clip','cuda_compared','production_admitted','generation_nfe')), 'wrong test scope')
    hist = negative['walks']['first']['layers']
    need(len(hist)==46 and hist[-1]['oracle']['violations']==2 and not negative['completed'], 'wrong negative control')
    passes = {}
    for name, w in r.get('walks', {}).items():
        need(name in ('first','repeat'), 'unexpected pass')
        layers = w.get('layers', [])
        complete = [z for z in layers if 'output_sha256' in z]
        need([z['index'] for z in layers]==list(range(len(layers))) and complete==layers[:len(complete)] and len(complete)<=50, 'inconsistent contiguous prefix')
        for i, z in enumerate(complete):
            need(z['oracle']['passed'] and z['successful_int8_launches']==52 and z['fa_launches']==1,'incomplete block')
            if i<45:
                need(all(z[k]==hist[i][k] for k in ('input_sha256','output_sha256','all_rows_sha256','sample_sha256','reference_sha256','domain')), 'wrong original prefix')
            else:
                need(z['second_oracle']['passed'] and z['dense']['submitted_queries']==56*12992 and z['dense']['wide_mm_calls']==3*56*13*13, 'uncertified full tail')
        passes[name] = dict(complete_blocks=len(complete), verified_integer_launches=sum(z['successful_int8_launches'] for z in complete), both_heads=all(k in w for k in ('video','audio')), last_attempted=layers[-1]['index'] if layers else None)
        if len(layers)>45:
            site=layers[45];p=site.get('rejected_control',{})
            if p:
                need(p['oracle']==hist[45]['oracle'] and p['sample_sha256']==hist[45]['sample_sha256'], 'negative not reproduced')
                passes[name]['old_violations']=p['oracle']['violations']
            if 'improved_failed_components' in site:
                xy=site['improved_failed_components'];need(len(xy)==2 and all(0<=v['candidate_abs']<=v['unchanged_limit']<v['control_abs'] for v in xy),'incorrect repaired components');passes[name]['repaired_coordinates']=xy
    if r['completed']:
        need(set(passes)=={'first','repeat'} and r['actual_full_returns']==2 and all(v['complete_blocks']==50 and v['both_heads'] for v in passes.values()) and r['runtime']['process_math_modes_restored'] and r['successful_int8_launches']==5200,'missing complete verified passes')
        a,b=(r['walks'][k] for k in ('first','repeat'))
        for x,y in zip(a['layers'],b['layers']):
            need(all(x[k]==y[k] for k in ('input_sha256','output_sha256','all_rows_sha256','sample_sha256','reference_sha256','domain')), 'changed output or original oracle on repeat')
            if x['index']>=45:need(x['full_attention_all_words_sha256']==y['full_attention_all_words_sha256'],'changed full tail after repeat')
        need(a['video']==b['video'] and a['audio']==b['audio'] and a['h2d_bytes']==b['h2d_bytes']==15494369280,'missing consistent heads or refills')
    return passes


def summarize_pair(r):
    need(r['run_id']=='e2e20261210c102' and not any(r[k] for k in ('production_admitted','cuda_compared','full_clip','denoiser_forwards')), 'wrong VAE scope')
    out = {k:r.get(k) for k in ('phase','error','repeat_different_fp32_words','trace_counts','contractions')}
    if r['completed']:
        need(r['c102_qualified'] and r['sampled_pair_qualified'] and len(r['published_pair_sha256'])==64 and r['runtime']['process_math_modes_restored'] and r['corrected_conv_sites']==34 and r['sampled_per_site_per_encode']==3,'incomplete qualified pair')
        for role in ('first','last'):
            a,b=(r['actual'][role+':'+str(i)] for i in (0,1));d=r['trace_drift'][role];counts=r['trace_counts']
            need(a['image_sha256']==b['image_sha256'] and a['output_sha256']==b['output_sha256'] and r['repeat_different_fp32_words'][role]==0 and counts[role+':0']==counts[role+':1']>34 and all(d[k]==0 for k in ('different_inputs','different_outputs')), 'unstable pair or intermediate trace')
        need(r['actual']['first:0']['output_sha256']!=r['actual']['last:0']['output_sha256'] and r['contractions']['max_k']<=256,'input pairing or K cap mismatch')
    else:need(not r.get('sampled_pair_qualified') and 'published_pair_sha256' not in r,'rejected pair must not be published')
    return out
