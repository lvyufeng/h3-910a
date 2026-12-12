"""#30 C127: count C123's DiT O.isfinite().all() checks, offline only.

python3 -B -S c127_guard_cost.py  # JSON on stdout; no worker imports

The gate pins the following call graph (zero-based steps and layers):
* c123_native_prefix.walk:159-174 -> long_block._once:118 calls attention
  once, after QKV. C107.domain -> C92.certify can refuse BEFORE route().
* C123.attention:126-138 calls C100._dense directly (not Hybrid.call), or
  C113.raw_call (= C107.raw_call). Neither C100.quarantine nor C121.step1_layer
  runs. C123.replay compares history, excluding C121's quarantine and poison.
  The setup witness uses C100._tile, not sealed FA. The independent tree and
  vector references are sampled rows, not extra attention dispatches.
* C107:79-85 unpacks O via C64.torch_unpack with C71.G, checks all of O
  once, then FP32 LSE. Only C109 also enters C105.whole_stats:105-109
  via C113.site.old, checking O[0,h] again for every head. Step 1 then
  returns; step 2 repeats domain, raw_call and whole_stats for pad poison.

These are logical check counts and element visits, NOT kernel counters, bytes
transferred, timings, speedups, or permission to replace either guard.
"""
from collections import Counter
from hashlib import sha256
import json
from math import prod
from pathlib import Path

if __package__:
    from . import c124_readonly_site as site
else:
    import c124_readonly_site as site

HERE = Path(__file__).resolve().parent
need = site.need
H, N, D = 56, 12992, 128  # two pad queries included; 12990 valid keys
C79, C109 = 'sealed-C79', 'sealed-C109-dual-limb'
DENSE = 'all-heads-all-live-keys-q1024-k1024-dual-signed-half-pv-fp32-tree-v1'
GLOBAL, CHANNEL, TILED = 'global', 'per_head_channel', 'per_head_channel_and_tiles'
# Pin the reviewed route, alias chain, shape, references and checks, not the
# evolving case registry or unrelated files staged on the original host.
SOURCES = (
    'c123_native_prefix.py', 'c123-admission.json', 'c121_request_fused_steps.py',
    'c119_native_update.py', 'c112_local_first_forward.py', 'c113_full_fused_dit.py',
    'c109_tail_layout.py', 'c107_confirmed_dit.py', 'c105_fused_tail.py',
    'c100_tail_precision.py', 'wide_global_attention.py', 'c92_certified_domain.py',
    'c89_primary_join.py', 'c80_corrected_stack.py', 'c74_tree_reference.py',
    'c71_raw_primary.py', 'c65_global_fa_oracle.py', 'c64_fenced_decode_fa.py',
    'c55_qkv.py', 'c51_long.py', 'long_block.py',
)
# Same independent pins as C124.prereqs; history authenticates the C123 gate,
# negative receipt and all three complete/partial files before JSON decoding.
READERS = {
    'c124_readonly_site.py': 'f236bd0a5b1158c9101f9e0eadd9e773b1d30308dc95967ce7327af4ff971c4a',
    'c124_abs_envelope.py': 'aff8fed7bf61ca47ec2ee2d9d68c602d81068c68ce9434b8834fd136870bdd3b',
}


def load():
    def read(name):
        return (HERE / name).read_bytes()

    for name, pin in READERS.items():
        need(sha256(read(name)).hexdigest() == pin, 'reader changed: ' + name)
    gate, receipt, walks = site.history(read('execution-gate.json'), read('ts58_c123_20261210.json'),
                                        [read(f'walk-{i}.json') for i in range(3)])
    for name in SOURCES:
        need(sha256(read(name)).hexdigest() == gate['sources'][name], 'C123 source changed: ' + name)
    need(receipt['admission_sha256'] == gate['sources']['c123-admission.json'] and
         receipt['phase'] == 'walk_2' and receipt['sealed_attention_handles'] == 2 and
         receipt['location'][-4:-1] == ['c123_native_prefix.py:attention:128',
                                        'c107_confirmed_dit.py:domain:85',
                                        'c92_certified_domain.py:certify:131'], 'wrong stop or route')
    return receipt, walks


def _method(d, refused):
    """Classify by terminal C92 method; global maxima are taken even on refinement."""
    m = d['method']
    need(d['limit'] == 16384 and d['certified'] is (not refused) and
         (d['cube_upper'] <= d['limit']) == (not refused), 'C92 verdict')
    if refused:
        need(m == TILED and d['examined_heads'] == 12 and d['refined_heads'] == 1 and
             (d['worst_head'], d['query_tile'], d['key_tile']) == (11, 8, 7) and
             d['tile_rows'] == 1024 and d['extra_extrema_d2h_bytes'] == (2*12 + 13+13)*D*4,
             'wrong tiled refusal')
    elif m == CHANNEL:
        need(d['examined_heads'] == H and d['refined_heads'] == 0 and
             d['query_tile'] is d['key_tile'] is None and d['extra_extrema_d2h_bytes'] == 2*H*D*4,
             'incomplete channel proof')
    else:
        need(m == GLOBAL and d['extra_extrema_d2h_bytes'] == 0 and 'examined_heads' not in d,
             'unknown or inconsistent global proof')
    return m


BASE = set('index input_sha256 domain score_abs_bound backend sample_sha256 reference_sha256 '
           'vector_reference_sha256 tree vector successful_int8_launches tiles all_rows_sha256 '
           'output_sha256 audit_s'.split())


def _completed(step, i, row):
    # Mirror C123.route:107-108 only AFTER a successful domain. Check the
    # precise row schema so a quarantined or extra launch cannot hide here.
    if step == 0:
        route = C79 if i < 45 else DENSE
    else:
        route = C79 if step == 1 and i < 37 else C109
    fields = BASE.copy()
    if step < 2:
        fields.add('prior_vector_reference_sha256')
    if route == DENSE:
        fields.add('dense')
    if route == C109:
        fields.update(('all_o_sha256', 'all_lse_sha256', 'lse'))
    if step == 2:
        fields.update(('poison_o_sha256', 'poison_lse_sha256'))
    need(set(row) == fields and row['backend'] == route, f'unexpected route or fields at {step}:{i}')
    need(row['successful_int8_launches'] == 52 and row['tiles'] == dict.fromkeys(('qkv','out','fc1','fc2'), 13)
         and row['score_abs_bound'] == row['domain']['cube_upper'] and
         all(row[k]['passed'] is True and row[k]['words'] == 3328 and row[k]['violations'] == 0
             for k in ('tree', 'vector')), 'incomplete layer')
    if route == DENSE:
        d = row['dense']
        need(d['completed_heads'] == H and d['submitted_queries'] == H*N and
             d['wide_mm_calls'] == 3*H*13*13, 'dense coverage')
    if route == C109:
        need(row['lse']['all_finite'] is True and row['lse']['violations'] == 0, 'LSE audit')
        if step == 2:
            need(all(row['poison_'+k] == row['all_'+k] for k in ('o_sha256', 'lse_sha256')),
                 'poison differs from clean O/LSE')
    return route


def _walk(step, record, walk):
    need(record['index'] == step and len(walk['layers']) == 50, 'incomplete walk')
    last = walk['first_input_live_sha256']
    routes = Counter()
    primary = Counter()
    poison = Counter()
    deeper = {CHANNEL: [], TILED: []}
    for i, row in enumerate(walk['layers']):
        need(type(row['index']) is int and row['index'] == i and row['input_sha256'] == last,
             'broken residual chain')
        refused = (step, i) == (2, 49)
        m = _method(row['domain'], refused)
        primary[m] += 1
        if m != GLOBAL:
            deeper[m].append(i)
        if refused:
            need(set(row) == {'domain', 'index', 'input_sha256'} and last == site.ENTRY,
                 'backend or output at pre-launch refusal')
            continue
        routes[_completed(step, i, row)] += 1
        if 'poison_o_sha256' in row:
            # Its own report d is not persisted: C123:138 requires equality.
            poison[m] += 1
        last = row['output_sha256']
    if step < 2:
        w = record['walk']
        need(record['next_step_index'] == step+1 and last == walk['final_live_sha256'] == w['final_live_sha256']
             and w['consumed_attention'] == {k: routes[k] for k in (C79, C109, DENSE)}
             and w['poison_launches'] == poison.total() == 0, 'walk counters or transition')
    else:
        need(set(record) == {'index', 'model_clocks_f32le', 'partial_walk_file', 'partial_walk_sha256'}
             and routes[C109] == poison.total() == 49, 'partial step miscounted')
    return dict(step=step, global_sites=primary[GLOBAL], refinement_layers=deeper,
                clean_c79=routes[C79], clean_c109=routes[C109], dense=routes[DENSE],
                poison_pairs=poison.total()), primary, poison


def _checks(shape, calls, per_call):
    checks = calls*per_call
    return dict(o_shape=list(shape), calls=calls, o_checks=checks, half_per_check=prod(shape),
                half_element_visits=checks*prod(shape))


def summary():
    receipt, walks = load()
    steps, primary, poison = [], Counter(), Counter()
    for i, (record, walk) in enumerate(zip(receipt['steps'], walks, strict=True)):
        detail, methods, extra = _walk(i, record, walk)
        steps.append(detail)
        primary.update(methods)
        poison.update(extra)
    c79 = sum(s['clean_c79'] for s in steps)
    c109 = sum(s['clean_c109'] for s in steps)
    dense = sum(s['dense'] for s in steps)
    pairs = poison.total()
    finished = c79+c109+dense
    need(primary.total() == finished+1 == 150 and pairs == 49, 'prefix coverage')
    stop = walks[2]['layers'][49]['domain']
    return dict(
        run=receipt['run_id'], gate_sha256=site.OLD_GATE, receipt_sha256=site.OLD_RECEIPT,
        recorded=dict(updates=receipt['sampler_updates'], completed_layers=finished,
                      primary_sites=primary.total(), terminal_methods=dict(primary), steps=steps,
                      refused=dict(step=2, layer=49, head=stop['worst_head'], q_tile=stop['query_tile'],
                                   k_tile=stop['key_tile'], examined_heads=stop['examined_heads'],
                                   upper=stop['cube_upper'], limit=stop['limit'])),
        derived=dict(poison_terminal_methods=dict(poison), all_terminal_methods=dict(primary+poison),
                     dense=dense, quarantined_c79=0, clean_c79=c79, clean_c109=c109, poison_c109=pairs,
                     raw_call=_checks((1,H,N,D), c79+c109+pairs, 1),
                     whole_stats=_checks((N,D), c109+pairs, H)),
        scope='Offline C123 DiT prefix only. Logical Half O checks, not measurements. '
              'whole_stats revisits C109 only; separate shape, not extra raw calls. '
              'Excludes FP32 LSE, dense, input checks and refused attention.')


if __name__ == '__main__':
    print(json.dumps(summary(), sort_keys=True, allow_nan=False))
