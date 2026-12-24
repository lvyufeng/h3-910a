"""C140: single-card 50-evaluation FL2VA generation with the original native AV decode.

C140 is the fifth registered single-card attempt.  C136 and C137 completed all fifty
real walk/update steps but aborted before verification on post-loop code defects: a
copied four-step store fill expectation (C136) and `store_closed` sampled one line
before the ExitStack closed the store (C137).  C138 fixed those and bound terminal row
digests through the already-used `p.ref.fp32_receipt`, but then the verify call
referenced `saved`, which lived in `main` and was never passed to `measure`, so C138
aborted with `NameError: name 'saved' is not defined` after all fifty steps and after
`store_closed=true`.  C140 passes that same `saved` dict into `measure`; the
`store_closed` sampling order, terminal row digest binding, and the documented
C77/C114/C120 process-local correction of decode_av's historical 62-character CANN
pin (restored afterwards) are retained.  C140 uses decode_av_c140.py, a copy of the
frozen decode_av.py with two `.eval()` calls added to the wrapper constructions plus
C111/C115 exact FP32 convolution routing around `model.decode_latent` in the audio
decoder; the historical 62-character CANN pin is corrected and restored in the worker
exactly as before.  C139's real generation proved the native audio `dec_in_proj`
Conv1d (lowered to a Conv2D with ACL_FLOAT operands) has no AIcoreEngine kernel under
the conditioning-inherited ACL_PRECISION_MODE=must_keep_origin_dtype (EZ3002); a fresh
decode process without that option passed synthetic preflights.  C140 keeps that exact
FP32 mode and replaces only the unsupported audio Conv1d/ConvTranspose1d dispatch with
the audited C111/C115 routing; weights, wrapper, topology, weight-norm, Snake,
padding, clamp, video decode and all other audio ops are unchanged, and
allow_fp32_to_fp16 is not enabled.  The request, weights, schedules, generation routing,
kernels and C135 four-step prefix replay are unchanged.

One long-lease (480 min) registration on dormant ts-58 physical card 0.  The request,
seed, weights, sigma tables, persistent 10+1 store, native Euler-eta0 updates and the
frozen C92/C134 domain certificates are the same ones used by C135.  Steps 0..3 replay
the accepted C135 rows (C121/C123 chain and the two refined layer-49 sites); steps 4..49
continue on the 50-layer sealed-C109-dual-limb backend with both full-key references,
sampled LSE, pad-poison and the residual timer checks.  After the 50th native update the
private decode_av_c140 module (decode_av.py plus two wrapper .eval() calls and the
exact FP32 audio convolution routing) decodes the terminal FP32 target rows to H.264/AAC and
publishes one clip.mp4.  The FA object needed by the native VAE decode is copied from the
prior C58/C64-audited pair when its exact object+metadata SHAs match, or otherwise built
in the private root from the pinned fa910a driver and required to match that same audited
binary.  Both SHAs are recorded in the receipt and the decoder module then uses only that verified
private pair (it never compiles).  This is one single-card diagnostic, not a
quality/throughput/P95/CUDA-parity claim or a production promotion.
"""
from __future__ import annotations
import argparse
import ctypes
import gc
import hashlib
import json
import math
import os
import re
import signal
import struct
import sys
import time
import traceback
import warnings
from contextlib import ExitStack
from pathlib import Path
from types import FunctionType

if __package__:
    from . import c123_native_prefix as p, c124_readonly_site as site
    from . import c134_refined_certificate as refined, c135_worker as w135
    from . import c140_cases as cases, c140_guard as guard
    from . import decode_av_c140 as dec, sgl_schedule as sgl
    from . import audio_fp32_route_c140 as aroute
else:
    import c123_native_prefix as p
    import c124_readonly_site as site
    import c134_refined_certificate as refined
    import c135_worker as w135
    import c140_cases as cases
    import c140_guard as guard
    import decode_av_c140 as dec
    import audio_fp32_route_c140 as aroute
    import sgl_schedule as sgl

c, need = p.c, p.need
RUN, SCOPE, STEPS = cases.RUN, cases.SCOPE, 50
ROOT = p.core.folder('c140')
LIMIT, MARGIN = cases.SECONDS, cases.MARGIN
ADMISSION = 'c140-admission.json'
C135_GATE = '89d3d6a3636813d45747a6b8ac689086b1c3e0c38284f9846c07290069e59c15'
C135_RECEIPT = '1c8ccfbbed095f535990c15f7e9bfe6afa3a7c8b4ef995de256b0c0ecbcbf554'
C135_WALKS = ('53bd4d347d5adb001b9cad9ce459a59350b8a715eddb4848a43913838a255ff6',
              '636a95ed63fc28241aa0004cd0814af9f44f0f4581b7f803e4a2ad9267a256bb',
              '45db24dc2e4c13416375478b8b728e7eee204f7172c16d617766a8712d792f44',
              '7db7c9559a01eee81338992e9bf6023947724b256f2ce1ae6e289e2b184f162f')
C135_STEPS = ('332d88fff5696e6cf7a8034d56c5afcff0bb8e65188511601c5cb2e4c1bc8989',
              '5f57eede3e03281ba45587fe03061016d58eaba165bd46b263720816c1105be8',
              'c5fa3abca32b42ef80f9927fa4d564ede0c343851f46c895d603e91261c98b31',
              '1ba00f4328f1a819cacd2085528e79dc374ad9c3f8d79ed4c5a15aa3e525e382')
C135_WORKER = 'bd38ce282a141e40eb4fb2720a616387dc5c837ea2722e57a779aad4302172af'
C135_CASES = '3a7faad26edc2c27247301ecb367e26ac69021891ef025887578d901270b92ba'
C135_GUARD = '8cfd9657a260b8001a9f9c56dfde5bfc895423b1bea397c48b596c26cf99a341'
C135_ADMISSION = '089d1162e601ba0f8ebe156b304e64db3c69d9979e0f016412fb1eed64a6002f'
NEW_PINS = {
    'c140_guard.py': 'a0c36311b1374396261ec707ecadcefdf6c61b0e27b1cae6d7c8fcd5ff87ac7e',
    'c140_cases.py': 'b085fb4b9ba68183b1c9b5c033a382b78584f1c38b3fcc9d49dbb7db1ef10034',
    'decode_av_c140.py': '62c4740acb60e7cbb78bdef577f138311a686377129472a4852dfa2f4e3cf49b',
    'audio_fp32_route_c140.py': 'edf632e37f4d7708b9b26c1d3a6e00e789c3c768916b108ffd1dd56ae814dfbd',
    'c111_audio_wide.py': '8a4e12215b3c770d3b8c8b83c195502de1bf3743af30411bdc8c3aa22f6c94ff',
    'c106_audio_decoder.py': 'f3a7e946b8c03b05d021fe6eee93d1a77785f1e55819ba3def59baabade4fbec',
    'decode_av.py': '347ff6062bbb848d9244fe8f257c76b622b4a3bf9b3aa6008d48b27b69612053',
    'vae_decode_r124.py': '4d5bbe4ff0f4b5d00757682b76465a16356aff5cc28b40f3caeb53e858731827',
    ADMISSION: 'cf34d957c62187cd102b7e60d6a9cd48401548fa3b5d11b0905e27be67374fd9',
}
ADMISSION_SHA = 'cf34d957c62187cd102b7e60d6a9cd48401548fa3b5d11b0905e27be67374fd9'
ROUTES = ('sealed-C79', 'sealed-C109-dual-limb', p.fused.q100.BACKEND)
DECODE_CANN_HISTORICAL = 'bbbda1c0f925b0e8673e8c83958d6bb333e0e7d3ed0eb389db1457d92b3b12'
DECODE_CANN_FULL = 'bbbda1c0f925b0e8673e8c83958d6bb333e0e7d3ed0eb389db1457d92b3c3b12'
CERT_RESERVE_BYTES = 512 << 20
OVERHEAD, PRODUCER, STORE, EXIT_S, UPDATE_S, SAFETY = 62.5, 635.9, 34.0, 10.0, 0.1, 1.10
FA_BUILD_S, DECODE_S = 45.0, 300.0
TAIL = FA_BUILD_S + DECODE_S
C79_RATE, C109_RATE, DENSE_RATE = 3.0213, 6.2, 40.4
WALK49 = (346.0, 168.0, 278.0, 278.0) + (310.0,) * 46
FIXED = OVERHEAD + PRODUCER + STORE + EXIT_S + UPDATE_S * STEPS + TAIL
ENTRY = FIXED + SAFETY * sum(WALK49)
FA_ALLOC, FA_ROWS, FA_HEADS, FA_DIM = 1920, 1797, 32, 64
FA_STEM = 'b1_h32_n1920_d64_br128_bc240_c32_k1797_v3'
FA_KNOWN_OBJ = '13969fa67d3738217478e1ef12e3e33871ef555b0decb3295a6fe5fa4ceb335f'
FA_KNOWN_META = '22f70fe265fcadf7a72860442e2ec4bcdfdfaf414dcef21e83de1998d3d0cfcd'
FA_KNOWN_ROOT = '/home/h3-convrot-i8-e2e20261210c58'
SHA = re.compile('[0-9a-f]{64}')
RRMSE = p.core.raw.q65.RRMSE
TILES = dict.fromkeys(p.core.lb.OPS, 13)
COARSE_KEYS = {'legacy_global', 'scaled_q_max', 'live_k_max', 'cube_upper', 'limit', 'method',
               'certified', 'extra_extrema_d2h_bytes'}
HEAD_KEYS = COARSE_KEYS | {'examined_heads', 'refined_heads', 'max_product_sum_units2',
                           'worst_head', 'query_tile', 'key_tile', 'tile_rows',
                           'head_channel_worst_seen', 'head_channel_upper_seen'}
NOVEL_KEYS = {'index', 'input_sha256', 'backend', 'domain', 'score_abs_bound', 'tree', 'vector',
              'sample_sha256', 'reference_sha256', 'vector_reference_sha256', 'lse',
              'all_o_sha256', 'all_lse_sha256', 'poison_o_sha256', 'poison_lse_sha256',
              'successful_int8_launches', 'tiles', 'all_rows_sha256', 'output_sha256', 'audit_s'}


def _metric(m):
    need(type(m) is dict and set(m) == {'words', 'passed', 'max_abs', 'max_row_rrmse', 'violations'},
         'oracle metric schema')
    need(m['passed'] is True and m['words'] == 3328 and m['violations'] == 0
         and type(m['max_abs']) is float and math.isfinite(m['max_abs']) and m['max_abs'] >= 0
         and type(m['max_row_rrmse']) is float and math.isfinite(m['max_row_rrmse'])
         and 0 <= m['max_row_rrmse'] <= RRMSE, 'oracle metric gate')


def _coarse(d, bound):
    need(type(d) is dict and d.get('certified') is True and d.get('limit') == 16384
         and type(d.get('cube_upper')) is float and math.isfinite(d['cube_upper'])
         and 0 <= d['cube_upper'] <= 16384 and d['cube_upper'] == bound, 'coarse domain')
    for key in ('legacy_global', 'scaled_q_max', 'live_k_max'):
        need(type(d[key]) is float and math.isfinite(d[key]) and d[key] >= 0, 'coarse scalar')
    method = d.get('method')
    if method == 'global':
        need(set(d) == COARSE_KEYS and d['extra_extrema_d2h_bytes'] == 0, 'global domain schema')
        return False
    need(method in ('per_head_channel', 'per_head_channel_and_tiles') and set(d) == HEAD_KEYS,
         'head domain schema')
    examined, refined_n = d['examined_heads'], d['refined_heads']
    need(type(examined) is int and 1 <= examined <= 56
         and type(refined_n) is int and 0 <= refined_n <= examined, 'examined/refined counts')
    need(d['extra_extrema_d2h_bytes'] == 2 * 128 * 4 * examined + 26 * 128 * 4 * refined_n,
         'extrema D2H bytes')
    need(d['tile_rows'] == 1024, 'tile rows')
    for key in ('worst_head', 'head_channel_worst_seen'):
        need(type(d[key]) is int and 0 <= d[key] < examined, 'head index')
    token = d['max_product_sum_units2']
    need(type(token) is str and re.fullmatch('[1-9][0-9]{0,26}', token) is not None, 'unit token')
    units2 = int(token)
    need(units2 <= 128 * 65504 * 65504 * (1 << 48), 'unit token bound')
    need(d['cube_upper'] == refined.base.upfloat(refined.base.cube_bound(units2))
         and d['cube_upper'] <= 16384, 'coarse upper formula')
    need(type(d['head_channel_upper_seen']) is float and math.isfinite(d['head_channel_upper_seen'])
         and d['head_channel_upper_seen'] >= d['cube_upper'], 'channel upper')
    if method == 'per_head_channel':
        need(refined_n == 0 and d['query_tile'] is None and d['key_tile'] is None, 'channel method')
    else:
        need(refined_n >= 1 and type(d['query_tile']) is int and 0 <= d['query_tile'] <= 12
             and type(d['key_tile']) is int and 0 <= d['key_tile'] <= 12, 'tile method')
    return False


def _domain(d, bound):
    need(type(d) is dict, 'domain type')
    if d.get('method') == 'refined_partition':
        refined.verify_report(d)
        need(d['certified'] is True and d['unresolved'] == [] and d['cube_upper'] <= 16384,
             'refined domain decision')
        need(d['cube_upper'] == bound, 'refined score bound')
        return True
    return _coarse(d, bound)


def _row_novel(row, j, backend):
    need(type(row) is dict and set(row) == NOVEL_KEYS, 'novel row schema')
    need(row.get('index') == j and row.get('successful_int8_launches') == 52
         and row.get('tiles') == TILES and row.get('backend') == backend, 'novel row identity')
    for key in ('input_sha256', 'output_sha256', 'all_rows_sha256'):
        need(type(row.get(key)) is str and SHA.fullmatch(row[key]) is not None, 'row sha')
    need(row['output_sha256'] != row['input_sha256'], 'unchanged residual')
    _metric(row['tree'])
    _metric(row['vector'])
    for key in ('sample_sha256', 'reference_sha256', 'vector_reference_sha256', 'all_o_sha256',
                'all_lse_sha256', 'poison_o_sha256', 'poison_lse_sha256'):
        need(type(row.get(key)) is str and SHA.fullmatch(row[key]) is not None, 'row digest')
    need(row['poison_o_sha256'] == row['all_o_sha256']
         and row['poison_lse_sha256'] == row['all_lse_sha256'], 'poison changed output/LSE')
    lse = row['lse']
    need(type(lse) is dict and set(lse) == {'all_finite', 'violations', 'max_abs'}
         and lse['all_finite'] is True and lse['violations'] == 0
         and type(lse['max_abs']) is float and math.isfinite(lse['max_abs']) and lse['max_abs'] >= 0,
         'LSE gate')
    need(type(row['audit_s']) is float and 0 < row['audit_s'] < 2100, 'row audit time')
    return _domain(row['domain'], row['score_abs_bound'])


def reviewed(raw):
    need(p.w.sh(raw) == ADMISSION_SHA and p.w.front.parse(raw) == PLAN, 'wrong C140 plan')
    return PLAN


PLAN = dict(scope='c140-single-card-full-50-step-generation-and-native-av-decode',
            c121_original=dict(p.PARENT),
            c123_original=dict(gate=site.OLD_GATE, receipt=site.OLD_RECEIPT,
                               walks=list(site.OLD_WALKS)),
            c135_original=dict(gate=C135_GATE, receipt=C135_RECEIPT,
                               walks=list(C135_WALKS), steps=list(C135_STEPS)),
            request_sha256=site.REQUEST, model_hash=site.MODEL, steps=STEPS,
            replay_steps=4, novel_backend='sealed-C109-all-50',
            certificate='c134_refined_partition_of_c92_16384',
            terminal_decode='decode_av_private_native_decode_v1_h264_aac',
            audio_convolution='c111_c115_exact_fp32_convolution_routing')


def route50(step, i):
    return FunctionType(p.route.__code__, {**p.route.__globals__, 'STEPS': STEPS}, 'route50',
                        p.route.__defaults__, p.route.__closure__)(step, i)


def counts(step):
    return {k: sum(route50(step, j) == k for j in range(50)) for k in ROUTES}


def fits(deadline, fixed_s, walks_s):
    return time.monotonic() + fixed_s + SAFETY * walks_s < deadline


def reproject(reserve, nxt, detail):
    need(type(nxt) is int and 1 <= nxt < STEPS, 'no measured walk to project from')
    seen = {k: [] for k in ROUTES}
    for z in detail['layers']:
        if z['backend'] in seen:
            seen[z['backend']].append(z['audit_s'])
    rate = {'sealed-C79': C79_RATE, 'sealed-C109-dual-limb': C109_RATE,
            p.fused.q100.BACKEND: DENSE_RATE}
    for k, s in seen.items():
        if s:
            s = sorted(s)
            rate[k] = s[len(s) // 2]
    tail = detail['input_and_scratch_s'] + detail['heads_s']
    same = counts(nxt - 1)
    for j in range(nxt, STEPS):
        want = counts(j)
        reserve[j] = max(reserve[j], sum(n * rate[k] for k, n in want.items()) + tail)
        if want == same:
            reserve[j] = max(reserve[j], detail['wall_audited_s'])
    return reserve


def scope_local(fn):
    need(fn in (p.w.originals, p.w.condition, p.old.load), 'not a request-scoped helper')
    return FunctionType(fn.__code__, {**fn.__globals__, 'ROOT': ROOT, 'RUN': RUN}, fn.__name__,
                        fn.__defaults__, fn.__closure__)


def prereqs(auth):
    need(auth() is True and ROOT == Path.cwd() == Path(__file__).resolve().parent and c.private_dir(ROOT)
         and (LIMIT, MARGIN) == (cases.SECONDS, cases.MARGIN), 'fresh C140 only')
    local = lambda name: c.read_small(ROOT / name, 16384, private=True)
    g = p.w.front.parse(local('execution-gate.json'))
    src = g['sources']
    inherited = set(cases.manifest()) - set(cases.NEW_FILES)
    need(g['run_id'] == RUN and g['scope'] == SCOPE and len(src) == len(cases.manifest()) == 108
         and set(src) == set(cases.manifest()) and len(inherited) == 98
         and set(cases.NEW_FILES) - set(NEW_PINS) == {'c140_worker.py'}, 'wrong C140 manifest')
    for name, pin in NEW_PINS.items():
        need(isinstance(pin, str) and len(pin) == 64 and set(pin) != {'P'} and src[name] == pin,
             'changed C140 source: ' + name)
    need(src['c140_worker.py'] == p.w.sh(c.read_small(Path(__file__).resolve(), 131072, private=True)),
         'changed C140 worker')
    r111 = aroute.import_route()
    route_modules = (aroute, r111, r111.base, r111.fixed, r111.limb, r111.av)
    for module in (site, site.env, p, p.fused.base, p.fused.q100.wide, refined, w135, guard,
                   cases, dec, sgl, *route_modules):
        path = Path(module.__file__).resolve()
        need(path.parent == ROOT and src[path.name] == p.w.sh(c.read_small(path, 131072, private=True)),
             'nonprivate dependency')
    raw = lambda d, name, cap=1 << 20: c.read_generated(d / name, cap, root=d)
    root135 = p.core.folder('c135')
    need(c.private_dir(root135), 'missing C135 root')
    gb135 = c.read_small(root135 / 'execution-gate.json', 16384, private=True)
    rb135 = raw(root135, 'receipt.json', 1 << 20)
    wb135 = [raw(root135, f'walk-{j}.json') for j in range(4)]
    sb135 = [raw(root135, f'complete-step-{j}.json') for j in range(4)]
    need(p.w.sh(gb135) == C135_GATE and p.w.sh(rb135) == C135_RECEIPT,
         'C135 original bytes changed')
    need(tuple(p.w.sh(x) for x in wb135) == C135_WALKS
         and tuple(p.w.sh(x) for x in sb135) == C135_STEPS, 'C135 walk/step bytes changed')
    g135 = p.w.front.parse(gb135)
    need(g135['run_id'] == 'e2e20261210c135' and g135['scope'] == 'convrot_ts58_card0_c135'
         and len(g135['sources']) == 98 and set(g135['sources']) == inherited
         and all(src[n] == h for n, h in g135['sources'].items() if n != 'round43_cases.py'),
         'inherited C135 manifest changed')
    need(src['c135_worker.py'] == C135_WORKER and src['c135_cases.py'] == C135_CASES
         and src['c135_guard.py'] == C135_GUARD and src['c135-admission.json'] == C135_ADMISSION,
         'C135 source identity')
    r135 = p.w.front.parse(rb135)
    saved135 = {f'walk-{j}': p.w.front.parse(wb135[j]) for j in range(4)}
    saved135.update({f'complete-step-{j}': p.w.front.parse(sb135[j]) for j in range(4)})
    need(r135['completed'] is True
         and r135['phase'] == 'verified_four_step_refined_domain_continuation'
         and r135['disposition'] == 'REVIEW_ONLY' and r135.get('error') is None
         and r135['admission_sha256'] == C135_ADMISSION
         and r135['execution_gate_sha256'] == C135_GATE
         and r135['runtime']['process_math_modes_restored'] is True
         and r135['completed_clips'] == 0 and r135['production_admitted'] is False
         and r135['cuda_compared'] is False and r135['generation_nfe'] is None,
         'C135 receipt not qualified')
    root123 = p.core.folder('c123')
    need(c.private_dir(root123), 'missing C123 root')
    g123, r123, walks123 = site.history(
        c.read_small(root123 / 'execution-gate.json', 16384, private=True),
        raw(root123, 'receipt.json', 262144), [raw(root123, f'walk-{j}.json') for j in range(3)])
    need(len(g123['sources']) == 90 and all(
        n in src and (n == 'round43_cases.py' or src[n] == h)
        for n, h in g123['sources'].items()), 'changed C123 manifest')
    w135.verify_after(saved135, walks123, r135)
    root124 = p.core.folder('c124')
    need(c.private_dir(root124), 'missing C124 root')
    gb124 = c.read_small(root124 / 'execution-gate.json', 16384, private=True)
    rb124 = raw(root124, 'receipt.json', 262144)
    wb124 = [raw(root124, f'walk-{j}.json') for j in range(3)]
    need(p.w.sh(gb124) == w135.C124_GATE and p.w.sh(rb124) == w135.C124_RECEIPT
         and tuple(p.w.sh(x) for x in wb124) == w135.C124_WALKS, 'C124 original bytes changed')
    r124 = p.w.front.parse(rb124)
    need(r124['run_id'] == 'e2e20261210c124' and r124['completed'] is True
         and r124['phase'] == 'diagnostic_only_no_third_return' and r124['disposition'] == 'REVIEW_ONLY'
         and r124.get('error') is None and r124['request_sha256'] == site.REQUEST
         and r124['model_hash'] == site.MODEL and r124['store_closed'] is True
         and r124['actual_positive_model_returns'] == r124['sampler_updates'] == 2
         and r124['completed_clips'] == 0 and r124['production_admitted'] is False
         and r124['cuda_compared'] is False and r124['generation_nfe'] is None
         and r124['diagnostic']['attention_enqueued'] is False
         and r124['diagnostic']['all_bounds_within_limit'] is True, 'C124 evidence not qualified')
    reviewed(local(ADMISSION))
    p.reviewed(local(p.ADMISSION))
    p.prev.reviewed(local('c121-admission.json'))
    p.old.reviewed_plan(local('c119-admission.json'))
    p.fused.review(local(p.fused.ADMISSION), src[p.fused.ADMISSION])
    pieces = {}
    for key, pins in (('c121', p.PARENT), ('c119', p.prev.FAIL), ('c112', p.old.HIST),
                      ('c113', p.prev.QUAL),
                      ('c109', dict(gate=p.fused.PINS['c109_gate'], receipt=p.fused.PINS['c109_receipt']))):
        root = p.core.folder(key)
        need(auth() and c.private_dir(root), 'missing private history: ' + key)
        gb = c.read_small(root / 'execution-gate.json', 16384, private=True)
        rb = raw(root, 'receipt.json', 262144)
        og = site.original(gb, pins['gate'])
        need(p.w.sh(rb) == pins['receipt'] and og['run_id'] == 'e2e20261210' + key
             and og['scope'] == 'convrot_ts58_card0_' + key
             and all(src.get(n) == h for n, h in og['sources'].items() if n != 'round43_cases.py'),
             'different original: ' + key)
        if key == 'c112':
            p.old.admission(rb, gb, p.old.HIST)
        pieces[key] = rb
    parent = p.parent(pieces['c121'])
    p.prev.check_failure(pieces['c119'])
    need(p.w.front.parse(pieces['c113'])['reviewed'] == p.fused.PINS
         and src[p.w.ADMISSION] == '5dc570d4289739921d608bd8c3eaccf59d796ab43b0f347e5ebef98689f17333',
         'prior admission')
    ctrl, request = scope_local(p.w.originals)(c, auth)
    need(request == p.old.REQUEST == site.REQUEST and p.ls.bp.FULL_SHA == site.MODEL,
         'request or weights')
    p.fused.accepted109(pieces['c109'], ctrl['c100'])
    r135['c135_refined_sites'] = [dict(z) for z in r135.get('refined_sites', ())]
    return ctrl, parent, walks123, \
        [saved135[f'walk-{j}'] for j in range(4)], \
        [saved135[f'complete-step-{j}'] for j in range(4)], r135


def replay_layer(row, hist, add_prior):
    # C123's replay() omitted poison fields and added prior_vector_reference;
    # C121's replay() compares every non-vector history field.  Do the same
    # without requiring the new row to already contain prior_vector_reference.
    omit = ('audit_s', 'vector_replay_audit', 'never_propagated_c79',
            'poison_o_sha256', 'poison_lse_sha256', 'prior_vector_reference_sha256')
    trace = p.prev.replay(row, {k: v for k, v in hist.items() if k not in omit})
    if add_prior:
        row['prior_vector_reference_sha256'] = trace['original_vector_reference_sha256']


def walk50(t, npu, lib, auth, st, io, disp, handles, step, rows, cap, media, md, clocks, hist, r,
           attention):
    layout = p.ref.dit.Layout(734, 700, 356, 11200, 2)
    need(auth() and md['live'] == p.core.L and p.core.L == 12990
         and st.stats['slot_payload_bytes'] * 40 == p.H2D, 'wrong live geometry or 10+1 payload')
    stats = st.stats
    ng = t.npu
    ng.synchronize()
    ng.reset_peak_memory_stats(0)
    begin = time.monotonic()
    at_start = len(disp.calls)
    h2d0 = stats['h2d_bytes']
    fills0 = stats['fills'][:]
    pack0, copy0 = stats['layout_read_pack_s'], stats['h2d_submit_sync_s']
    op = p.core._Primary(t, npu, lib, handles[0], auth, None)
    op.guard = auth
    op.fused = handles[1]
    x = io.embed(layout, rows['text'], *media)
    aux = p.core.fixture.prepare_inputs(t, st, x, md)
    last, _ = p.core.residual_words(t, x)
    r.update(first_input_live_sha256=last, layers=[])
    ng.synchronize()
    back = time.monotonic()
    r['input_and_scratch_s'] = back - begin
    if hist is not None:
        need(last == hist['first_input_live_sha256'], 'changed historical ingress')
    for i in range(50):
        layer_begin = time.monotonic()
        need(auth(), 'lease expired before layer')
        at = len(disp.calls)
        z = dict(index=i, input_sha256=last)
        r['layers'].append(z)

        def att(q, k, v, n_pad):
            need('domain' not in z and tuple(disp.calls[at:]) == p.core.KERNEL_ORDER[:13],
                 'duplicate or premature attention')
            return attention(t, op, step, i, q, k, v, n_pad, z)

        with st.layer(i) as layer:
            y, _, ct = p.core.lb._once(t, layer, x, *aux, att, tile=1024, collect=False, poison=False)
        need(tuple(disp.calls[at:]) == p.core.KERNEL_ORDER and ct == dict.fromkeys(p.core.lb.OPS, 13)
             and z['tree']['passed'] and z['vector']['passed'], 'lost native projection/attention')
        new, allrows = p.core.residual_words(t, y)
        need(new != last, 'unchanged checked residual')
        z.update(successful_int8_launches=len(disp.calls) - at, tiles=ct,
                 all_rows_sha256=allrows, output_sha256=new)
        if hist is not None:
            replay_layer(z, hist['layers'][i], step < 2)
        z['audit_s'] = time.monotonic() - layer_begin
        p.ls._memory(t, 0, p.ref.RESERVE, p.ref.LIMIT)
        last = new
        x = y
    ng.synchronize()
    end_bb = time.monotonic()
    full, ret = p.heads(t, io, layout, x, clocks, cap.branch)
    ng.synchronize()
    end_heads = time.monotonic()
    r.update(backbone_including_oracles_s=end_bb - back, heads_s=end_heads - end_bb,
             video=p.ref.fp32_receipt(t, ret[0]), audio=p.ref.fp32_receipt(t, ret[1]),
             final_live_sha256=last, int8_launches=len(disp.calls) - at_start,
             h2d_bytes=p.stream_charge(h2d0, stats['h2d_bytes'], fills0, stats['fills'],
                                       len(disp.calls) - at_start),
             layout_read_pack_s=stats['layout_read_pack_s'] - pack0,
             h2d_submit_sync_s=stats['h2d_submit_sync_s'] - copy0,
             peak_reserved=ng.max_memory_reserved(0))
    need(r['peak_reserved'] <= p.ref.LIMIT, 'memory cap exceeded')
    r['wall_audited_s'] = time.monotonic() - begin
    if hist is not None:
        need(all(r[k] == hist[k] for k in ('video', 'audio', 'final_live_sha256')),
             'wrong historical dual heads or final residual')
    return full, ret


def canon(value):
    return (json.dumps(value, allow_nan=False, sort_keys=True, separators=(',', ':')) + '\n').encode()


def _fp32_receipt(rec, shape):
    need(type(rec) is dict and set(rec) == {'shape', 'dtype', 'sha256', 'finite'}
         and rec['shape'] == list(shape) and rec['dtype'] == 'FP32' and rec['finite'] is True
         and type(rec['sha256']) is str and SHA.fullmatch(rec['sha256']) is not None,
         'fp32 receipt schema')


def _clocks(sigv, siga, index):
    tv, ta = 1.0 - sigv[index], 1.0 - siga[index]
    tc = max(tv, 0.999)
    return p.old.n._fp_words((tv, ta, tc))


def _update_cert(u, sigv, siga, i):
    need(type(u) is dict and set(u) == {'video', 'audio'}, 'native update keys')
    for role, sig, words in (('video', sigv, 11200 * 96), ('audio', siga, 356 * 32)):
        row = u[role]
        need(type(row) is dict
             and set(row) == {'words', 'changed', 'delta', 'max_abs', 'max_normalized'}
             and row['words'] == words and type(row['changed']) is int
             and 0 < row['changed'] <= words
             and row['delta'] == sig[i] - sig[i + 1]
             and type(row['max_abs']) is float and math.isfinite(row['max_abs']) and row['max_abs'] >= 0
             and type(row['max_normalized']) is float and 0 <= row['max_normalized'] <= 1,
             'native update certificate')


def verify_steps(saved, r, walks135, steps135):
    need(r['actual_positive_model_returns'] == r['sampler_updates'] == STEPS
         and [row['index'] for row in r['steps']] == list(range(STEPS))
         and r['store_closed'] is True and r['store_open_count'] == 1
         and r['head_load_count'] == 1 and r['sealed_attention_handles'] == 2
         and r['integer_registrations'] == 4 and r['final_fills'] == [1] * 10 + [50] * 40
         and r['total_step_h2d_bytes'] == STEPS * p.H2D
         and r['total_int8_launches'] == STEPS * 2600, 'incomplete fifty-step series')
    required = ({f'walk-{i}' for i in range(STEPS)}
                | {f'complete-step-{i}' for i in range(STEPS)})
    need(required <= set(saved), 'missing walk or step record')
    need(len(r.get('complete_step_sha256', ())) == STEPS, 'missing complete step digests')
    sigv = struct.unpack('<51f', bytes.fromhex(r['native_tables']['video']['f32le']))
    siga = struct.unpack('<51f', bytes.fromhex(r['native_tables']['audio']['f32le']))
    refined_sites = []
    for i in range(STEPS):
        detail = saved[f'walk-{i}']
        layers = detail['layers']
        need(len(layers) == 50, 'walk layer count')
        need(detail['first_input_live_sha256'] == layers[0]['input_sha256']
             and detail['final_live_sha256'] == layers[-1]['output_sha256'],
             'walk residual boundary %d' % i)
        for j in range(1, 50):
            need(layers[j]['input_sha256'] == layers[j - 1]['output_sha256'],
                 'walk residual chain %d %d' % (i, j))
        _fp32_receipt(detail['video'], (11200, 96))
        _fp32_receipt(detail['audio'], (356, 32))
        need(type(r['steps'][i]['next_targets']) is list
             and len(r['steps'][i]['next_targets']) == 2, 'step target list')
        _fp32_receipt(r['steps'][i]['next_targets'][0], (11200, 96))
        _fp32_receipt(r['steps'][i]['next_targets'][1], (356, 32))
        summary = {k: v for k, v in detail.items() if k != 'layers'}
        summary.update(consumed_attention=routes_of(detail),
                       poison_launches=0 if i < 2 else 50)
        need(r['steps'][i].get('walk') == summary, 'walk summary mismatch %d' % i)
        need(r['steps'][i].get('model_clocks_f32le') == _clocks(sigv, siga, i),
             'model clock %d' % i)
        _update_cert(r['steps'][i]['native_update'], sigv, siga, i)
        need(r['steps'][i]['next_step_index'] == i + 1, 'next step index %d' % i)
        if i < STEPS - 1:
            need(r['steps'][i].get('next_native_clocks_f32le') == _clocks(sigv, siga, i + 1),
                 'next clock %d' % i)
        need(r['steps'][i].get('walk_sha256') == p.w.sh(canon(detail)),
             'walk digest mismatch %d' % i)
        need(r['steps'][i].get('walk_file') == f'walk-{i}.json'
             and r['complete_step_sha256'][i]
             == p.w.sh(canon(saved[f'complete-step-{i}'])), 'step digest mismatch %d' % i)
        if i < 4:
            hist = walks135[i]
            need(len(hist['layers']) == 50
                 and detail['first_input_live_sha256'] == hist['first_input_live_sha256'],
                 'C135 ingress mismatch %d' % i)
            for j in range(50):
                row, hrow = layers[j], hist['layers'][j]
                need(row['index'] == j and row['successful_int8_launches'] == 52
                     and row['domain']['certified'] is True,
                     'C135 layer identity %d %d' % (i, j))
                replay_layer(row, hrow, i < 2)
                need(set(row) == set(hrow), 'C135 layer schema %d %d' % (i, j))
                if i in (2, 3):
                    need(row['poison_o_sha256'] == hrow['poison_o_sha256']
                         and row['poison_lse_sha256'] == hrow['poison_lse_sha256'],
                         'C135 poison mismatch %d %d' % (i, j))
            need(all(detail[k] == hist[k] for k in
                     ('video', 'audio', 'final_live_sha256', 'int8_launches', 'h2d_bytes')),
                 'C135 walk mismatch %d' % i)
            need(all(r['steps'][i][k] == steps135[i][k] for k in
                     ('model_clocks_f32le', 'native_update', 'next_step_index',
                      'next_native_clocks_f32le', 'next_targets')),
                 'C135 transition mismatch %d' % i)
        if i >= 2:
            need(routes_of(detail) == {'sealed-C79': 0, 'sealed-C109-dual-limb': 50,
                                       p.fused.q100.BACKEND: 0}, 'wrong step %d routing' % i)
            need(sum('poison_o_sha256' in z for z in layers) == 50, 'missing poison rows %d' % i)
            for j, row in enumerate(layers):
                need(row['index'] == j and row['successful_int8_launches'] == 52
                     and row['domain']['certified'] is True
                     and row['poison_o_sha256'] == row['all_o_sha256']
                     and row['poison_lse_sha256'] == row['all_lse_sha256'],
                     'step %d layer %d incomplete' % (i, j))
                if _row_novel(row, j, 'sealed-C109-dual-limb'):
                    refined.verify_report(row['domain'])
                    refined_sites.append(dict(
                        step=i, layer=j, method=row['domain']['method'],
                        worst_head=row['domain']['worst_head'],
                        cube_upper=row['domain']['cube_upper'],
                        unresolved=row['domain']['unresolved']))
        else:
            need(all(row['domain'].get('method') != 'refined_partition' for row in layers),
                 'refined domain in replay step %d' % i)
    need(any(s['step'] == 2 and s['layer'] == 49 for s in refined_sites),
         'C135 refined site absent')
    need(all(s['unresolved'] == [] for s in refined_sites), 'unresolved refined site')
    r['refined_sites'] = refined_sites
    return refined_sites


def routes_of(detail):
    layers = detail['layers']
    return {k: sum(z.get('backend') == k for z in layers) for k in ROUTES}


def prepare_fa(root):
    """Obtain the exact C58/C64-audited masked FA pair in the private root."""
    import fa910a as fa
    need(Path(fa.__file__).resolve() == ROOT / 'fa910a.py', 'fa driver origin')
    fa._LIB_PATH = str(c.BRIDGE)
    fa._KERNEL_DIR = str(ROOT / 'fa_cache')
    core = fa._runtime_core_budget()
    need(type(core) is int and 1 <= core <= 32, 'FA core budget')
    br, bc = fa.pick_tile(FA_ALLOC, 128), fa.pick_tile(FA_ALLOC, 304)
    key = fa._kernel_cache_key(1, FA_HEADS, FA_ALLOC, FA_DIM, br, bc, core, FA_ROWS)
    need(key == FA_STEM, 'FA kernel key differs from accepted C58/C64 stem')
    dpath = ROOT / 'fa_cache' / key
    pth = dpath / (key + '.o')
    meta = pth.with_suffix('.json')
    source_root = p.core.folder('c58')
    source = None
    if (c.private_dir(source_root) if source_root.is_dir() else False):
        src_obj = source_root / 'fa_cache' / key / (key + '.o')
        src_meta = src_obj.with_suffix('.json')
        if src_obj.is_file() and src_meta.is_file():
            raw_obj = c.read_generated(src_obj, 32 << 20, root=source_root)
            raw_meta = c.read_generated(src_meta, 128 << 10, root=source_root)
            if (p.w.sh(raw_obj) == FA_KNOWN_OBJ and p.w.sh(raw_meta) == FA_KNOWN_META):
                dpath.mkdir(mode=0o700, parents=True, exist_ok=True)
                need(c.private_dir(dpath), 'FA cache directory')
                if not pth.exists():
                    fd = os.open(pth, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_CLOEXEC, 0o600)
                    with os.fdopen(fd, 'wb') as f:
                        f.write(raw_obj)
                if not meta.exists():
                    fd = os.open(meta, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_CLOEXEC, 0o600)
                    with os.fdopen(fd, 'wb') as f:
                        f.write(raw_meta)
                source = 'copied_c58_c64_audited_pair'
    if source is None:
        need(not pth.exists() and not meta.exists(), 'unproved existing FA pair')
        # Resolve the accepted compiler package from the copied runtime before
        # the stock builder inserts its legacy /tmp/fa_pkg fallback.
        import importlib
        rt_fa = (c.RUNTIME / 'fa').resolve(strict=True)
        for modname in ('flash_attention.ops.flash_attention.flash_attention_fwd',
                        'flash_attention.ops.flash_attention.tiling_strategy.strategy'):
            mod = importlib.import_module(modname)
            need(Path(mod.__file__).resolve().is_relative_to(rt_fa),
                 'FA compiler package origin')
        obj, kernel, bd = fa._build(1, FA_HEADS, FA_ALLOC, FA_DIM, key_seq_limit=FA_ROWS)
        need(Path(obj) == pth and kernel == key + '__kernel0', 'FA build returned another object')
        source = 'fresh_build_from_pinned_driver'
    raw_obj = c.read_generated(pth, 32 << 20, root=ROOT)
    raw_meta = c.read_generated(meta, 128 << 10, root=ROOT)
    obj_sha, meta_sha = p.w.sh(raw_obj), p.w.sh(raw_meta)
    need((obj_sha, meta_sha) == (FA_KNOWN_OBJ, FA_KNOWN_META),
         'FA pair does not equal the C58/C64 fenced audited object')
    need(raw_obj[:4] == b'\x7fELF', 'FA object is not ELF')

    def pairs(items):
        out = {}
        for k, v in items:
            need(k not in out, 'duplicate FA metadata field')
            out[k] = v
        return out

    m = json.loads(raw_meta, object_pairs_hook=pairs)
    bd = m.get('blockDim')
    need(m.get('sha256') == obj_sha and m.get('binFileName') == key
         and m.get('binFileSuffix') == '.o' and m.get('kernelName') == key + '__kernel0'
         and m.get('magic') == 'RT_DEV_BINARY_MAGIC_ELF' and m.get('coreType') == 'AiCore'
         and type(bd) is int and 1 <= bd <= core
         and m.get('fa910a_key_seq_limit') == FA_ROWS and m.get('fa910a_kernel_version') == 3,
         'FA metadata/object identity')
    params = m.get('parameters')
    need(type(params) is list and len(params) == 5 and params[:3] == [None] * 3,
         'FA QKVOL ABI')
    return fa, dict(key=key, object_sha256=obj_sha, metadata_sha256=meta_sha,
                    block_dim=bd, cores=core, sequence=FA_ROWS, allocation=FA_ALLOC,
                    source=source, c58_c64_audited=True)


def measure(t, npu, lib, auth, ctrl, h, r, save, saved, deadline, begin, walks135, steps135):
    ng = t.npu
    attention = FunctionType(
        p.attention.__code__,
        {**p.attention.__globals__, 'route': route50, 'fused': w135._FusedProxy(deadline)},
        'c140_attention', p.attention.__defaults__, p.attention.__closure__)
    reserve = list(WALK49)
    r['budget'] = dict(fixed_s=FIXED, safety=SAFETY, walk_projection_s=reserve[:],
                       tail_s=TAIL, fa_build_s=FA_BUILD_S, decode_s=DECODE_S,
                       projected_from_entry_s=ENTRY,
                       projected_from_start_s=ENTRY + time.monotonic() - begin,
                       limit_s=LIMIT, entry_elapsed_s=time.monotonic() - begin)
    need(auth() and fits(deadline, FIXED, sum(reserve)),
         'insufficient C140 fifty-step envelope before producers')
    r['phase'] = 'av_codec_preflight'
    import av
    codecs = (('libx264', 'w', 'is_encoder'), ('aac', 'w', 'is_encoder'),
              ('h264', 'r', 'is_decoder'), ('aac', 'r', 'is_decoder'))
    need(all(getattr(av.Codec(codec, direction), kind) for codec, direction, kind in codecs),
         'required installed MP4 codecs unavailable')
    r['av_codec_preflight'] = dict(pyav=str(getattr(av, '__version__', 'unknown')),
                                   checked=[list(x) for x in codecs])
    r['phase'] = 'vae_component_preflight'
    roles, _stamps = dec._verify_components(dec.MODEL, ROOT / 'component-identities-323.json', auth)
    need(len(roles) == 31, 'VAE component census')
    r['vae_component_preflight'] = dict(objects=len(roles),
                                        bytes=sum(row['bytes'] for row in roles.values()))
    r['phase'] = 'native_vae_fa_prebuild'
    start = time.monotonic()
    fa, fa_pins = prepare_fa(ROOT)
    r['fa_prebuild'] = dict(fa_pins)
    r['fa_prebuild_s'] = time.monotonic() - start
    ops = scope_local(p.old.load)(t, auth)
    src = p.w.preparing(t, auth)
    start = time.monotonic()
    r['phase'] = 'conditioning'
    rows = scope_local(p.w.condition)(t, auth, save, ctrl)
    r['producer_s'] = time.monotonic() - start
    start = time.monotonic()
    cap, media, md, clocks = p.old._capture_front(t, src, rows, auth, ctrl['c110']['setup'], r)
    need(all(h[k] == r[k] for k in ('native_tables', 'model_role_f64le', 'inverse_sha256',
                                     'unique_f32le', 'position_fp32_sha256',
                                     'augmented_anchor_sha256', 'live_noise')),
         'different genuine first request rows')
    state = p.old._state(ops, cap)
    del rows['raw'], rows['pair']
    gc.collect()
    ng.synchronize()
    r['native_front_s'] = time.monotonic() - start
    r['budget']['post_producer_walk_projection_s'] = reserve[:]
    need(auth() and fits(deadline, STORE + EXIT_S + UPDATE_S * STEPS + TAIL, sum(reserve)),
         'insufficient time to open store and finish fifty steps')
    r['phase'] = 'one_store_setup'
    start = time.monotonic()
    p.fused.q100.wide._runtime(t, auth)
    p.witnesses(t, h)
    store_closed = False
    with ExitStack() as ctx:
        handles = []
        for obj, sym in ((p.core.object_for({'pins': p.fused.PINS}), p.core.SYMBOL),
                         (p.fused.fused_object(p.fused.PINS), p.fused.site.SYM)):
            _, path = ctx.enter_context(c.sealed_kernel_object(obj))
            hh = lib.fa910a_register(os.fsencode(path), sym.encode())
            need(hh and hh not in handles, 'invalid/aliased primary/fused handles')
            handles.append(hh)
        del obj
        disp = p.core._INT8Dispatch(lib)
        st = ctx.enter_context(p.ls.open_store(
            t, npu, disp, authorize=auth, workspace_reserve_bytes=p.ref.RESERVE,
            process_limit_bytes=p.ref.LIMIT, verify_upload=False))
        need(st.stats['full_sha256'] == p.ls.bp.FULL_SHA and st.stats['registrations'] == 4
             and st.stats['marker_count'] == 200 and st.stats['fills'] == [1] * 10 + [0] * 40,
             'wrong shared store initialization')
        io = p.ref._head(st, t, auth)
        need(ctrl['c100']['head_weight_sha256'] == {k: z[2] for k, z in p.ref.dit.PINS.items()},
             'changed head weights')
        p.ls._memory(t, p.core.lb.workspace_bytes(p.core.N, p.core.N), p.ref.RESERVE, p.ref.LIMIT)
        ng.synchronize()
        initial_bytes = st.stats['h2d_bytes']
        r.update(store_setup_s=time.monotonic() - start, store_open_count=1,
                 initial_store_h2d_bytes=initial_bytes, head_load_count=1,
                 sealed_attention_handles=2, integer_registrations=4,
                 model_hash=p.ls.bp.FULL_SHA)
        last_detail = None
        terminal_video_rows = terminal_audio_rows = None
        walks_begin = time.monotonic()
        for i in range(STEPS):
            if last_detail is not None:
                reproject(reserve, i, last_detail)
            used = time.monotonic() - walks_begin
            overrun = max(0.0, used - sum(reserve[:i]))
            remaining = sum(reserve[i:]) + overrun
            r['budget']['walk_projection_s'] = reserve[:]
            r['budget']['remaining_projection_s'] = (TAIL + EXIT_S + UPDATE_S * (STEPS - i)
                                                      + SAFETY * remaining)
            r['budget']['boundary_elapsed_s'] = time.monotonic() - begin
            need(auth() and fits(deadline, TAIL + EXIT_S + UPDATE_S * (STEPS - i), remaining)
                 and state.step_index == i, 'insufficient margin or bad request index')
            row = {'index': i, 'model_clocks_f32le': p.old.n._fp_words(clocks)}
            r['steps'].append(row)
            r['phase'] = f'walk_{i}'
            detail = {}
            row['inflight_walk'] = detail
            full, ret = walk50(t, npu, lib, auth, st, io, disp, handles, i, rows, cap, media,
                               md, clocks, walks135[i] if i < 4 else None, detail, attention)
            r['actual_positive_model_returns'] += 1
            seen = routes_of(detail)
            need(seen == counts(i) and sum('poison_o_sha256' in z for z in detail['layers'])
                 == (0 if i < 2 else 50), 'unexpected routing/count')
            row['walk'] = {k: v for k, v in detail.items() if k != 'layers'}
            row['walk']['consumed_attention'] = seen
            row['walk']['poison_launches'] = 0 if i < 2 else 50
            row['walk_file'] = f'walk-{i}.json'
            row['walk_sha256'] = save(f'walk-{i}', detail)
            del row['inflight_walk']
            last_detail = detail
            r['phase'] = f'original_update_{i}'
            start = time.monotonic()
            row['native_update'] = advance50(t, ops, state, full, ret, clocks, i, auth)
            r['sampler_updates'] += 1
            del ret, full
            k = ops.keys
            if i == STEPS - 1:
                # The native schedule indexes sigmas[step+1]; after the 50th
                # update state.step_index is 50, so the next-step repack is
                # undefined and must not be called.  The terminal target rows
                # are the live video/audio rows carried by that updated state.
                need(state.step_index == STEPS and t.equal(state.latents[:700],
                                                           state.extra[k['_STEP_COND_ANCHOR']]),
                     'terminal anchor drift')
                terminal_video_rows = state.latents[700:].contiguous()
                terminal_audio_rows = state.extra[k['_STEP_AUDIO_ROWS']].contiguous()
                need(tuple(terminal_video_rows.shape) == (11200, 96)
                     and tuple(terminal_audio_rows.shape) == (356, 32),
                     'terminal row geometry')
                row.update(next_step_index=state.step_index,
                           next_targets=[p.ref.fp32_receipt(t, z)
                                         for z in (terminal_video_rows, terminal_audio_rows)],
                           audited_update_repack_s=time.monotonic() - start,
                           terminal_rows=True)
            else:
                media, md, clocks = p.old._repack(t, ops, state, md)
                row.update(next_native_clocks_f32le=p.old.n._fp_words(clocks),
                           next_step_index=state.step_index,
                           next_targets=[p.ref.fp32_receipt(t, z) for z in (media[2], media[1])],
                           audited_update_repack_s=time.monotonic() - start)
            if i < 4:
                check_keys = ('native_update', 'next_step_index', 'next_targets')
                if i < STEPS - 1:
                    check_keys += ('next_native_clocks_f32le',)
                need(all(row[k2] == steps135[i][k2] for k2 in check_keys),
                     'C135 original transition not reproduced')
            save(f'complete-step-{i}', row)
            need(auth() and time.monotonic() < deadline, 'expired after native transition')
        need(st.stats['fills'] == [1] * 10 + [50] * 40
             and st.stats['h2d_bytes'] - initial_bytes == STEPS * p.H2D
             and len(disp.calls) == STEPS * 2600
             and state.step_index == r['actual_positive_model_returns']
             == r['sampler_updates'] == STEPS, 'incomplete persistent-store series')
        r.update(total_step_h2d_bytes=st.stats['h2d_bytes'] - initial_bytes,
                 total_int8_launches=len(disp.calls), final_fills=st.stats['fills'][:])
        start = time.monotonic()
    ng.synchronize()
    r['store_exit_s'] = time.monotonic() - start
    r['store_closed'] = st._plan.closed and not st._slots and not st._regs
    need(r['store_closed'] is True, 'store resources not released')
    st = io = disp = handles = ops = src = cap = state = None
    gc.collect()
    if hasattr(ng, 'empty_cache'):
        ng.empty_cache()
    verify_steps(saved, r, walks135, steps135)
    del rows, media, md, walks135, steps135
    gc.collect()
    if hasattr(ng, 'empty_cache'):
        ng.empty_cache()
    # The unchanged C135 receipt verifier already proved the first four steps;
    # the function above re-derives every site, including all later refinements.
    need(auth() and time.monotonic() < deadline, 'expired after fifty verified steps')
    video_rows, audio_rows = terminal_video_rows, terminal_audio_rows
    need(video_rows.dtype == audio_rows.dtype == t.float32
         and tuple(video_rows.shape) == (11200, 96) and tuple(audio_rows.shape) == (356, 32)
         and video_rows.device == audio_rows.device == t.device('npu:0')
         and video_rows.is_contiguous() and audio_rows.is_contiguous(),
         'terminal target rows')
    vt = r['steps'][-1]['next_targets'][0]['sha256']
    at = r['steps'][-1]['next_targets'][1]['sha256']
    need(p.ref.fp32_receipt(t, video_rows)['sha256'] == vt
         and p.ref.fp32_receipt(t, audio_rows)['sha256'] == at,
         'terminal rows differ from fp32 receipts')
    tables = r['native_tables']
    need(tables['video']['boundaries'] == 51 and tables['video']['intervals'] == 50
         and tables['audio']['boundaries'] == 51 and tables['audio']['intervals'] == 50
         and tables['video']['sha256'] == p.old.TABLES['video']
         and tables['audio']['sha256'] == p.old.TABLES['audio'], 'native schedule tables')
    vb, ab = bytes.fromhex(tables['video']['f32le']), bytes.fromhex(tables['audio']['f32le'])
    tables_sha = sgl._binding(vb, ab)
    steps_ledger = [dict(index=i, block_calls=50, fa_calls=50,
                         video_target_sha256=r['steps'][i]['next_targets'][0]['sha256'],
                         audio_target_sha256=r['steps'][i]['next_targets'][1]['sha256'])
                    for i in range(STEPS)]
    sampler = dict(request_sha256=p.old.REQUEST, phase='complete_latents', mode='diagnostic_full',
                   terminal_denoise=True, completed=True, nfe=STEPS, updates=STEPS,
                   attempted_steps=STEPS, schedule_intervals=50, planned_evaluations=STEPS,
                   requested_steps=50, next_sigma_video=0.0, next_sigma_audio=0.0,
                   tables_sha256=tables_sha, steps=steps_ledger,
                   final_video_rows_sha256=steps_ledger[-1]['video_target_sha256'],
                   final_audio_rows_sha256=steps_ledger[-1]['audio_target_sha256'])
    r['terminal'] = dict(video_rows_sha256=vt, audio_rows_sha256=at,
                         tables_sha256=tables_sha,
                         sampler_ledger=sampler)
    r['phase'] = 'native_av_decode'
    need(auth() and time.monotonic() < deadline, 'expired before native decode')
    cann_file = dec.CANN_ENV.resolve(strict=True)
    need(cann_file == (c.SDK / 'set_env.sh').resolve(strict=True)
         and dec.CANN_SHA == DECODE_CANN_HISTORICAL and len(dec.CANN_SHA) == 62
         and guard.CANN == DECODE_CANN_FULL,
         'unexpected historical decode_av CANN pin or SDK source')
    measured_cann = p.w.sh(c.read_small(cann_file, 128 << 10))
    need(measured_cann == guard.CANN and len(measured_cann) == 64,
         'actual set_env.sh differs from C140 guard CANN')
    decode_source_sha = p.w.sh(c.read_small(
        Path(dec.__file__).resolve(strict=True), 131072, private=True))
    old_dec_pin = dec.CANN_SHA
    r['decode_cann_pin_correction'] = dict(
        before=old_dec_pin, after=measured_cann, guard=guard.CANN,
        observed_env_sha256=measured_cann, historical_source_sha256=decode_source_sha,
        restored=False)
    dec.CANN_SHA = measured_cann
    try:
        decoded = dec.decode_and_write(
            video_rows, audio_rows, private_root=ROOT,
            role_manifest=ROOT / 'component-identities-323.json', authorize=auth,
            fa_kernel_pins=dict(object_sha256=fa_pins['object_sha256'],
                                metadata_sha256=fa_pins['metadata_sha256']),
            request_sha256=p.old.REQUEST, dit_sha256=site.MODEL, sampler_receipt=sampler)
    finally:
        dec.CANN_SHA = old_dec_pin
        r['decode_cann_pin_correction']['restored'] = dec.CANN_SHA == old_dec_pin
    need(r['decode_cann_pin_correction']['restored'] is True,
         'decode_av historical CANN pin was not restored')
    r['decode'] = decoded
    r['media'] = dict(decoded['media'])
    need(auth() and time.monotonic() < deadline, 'expired after native decode')
    r['completed_clips'] = 1
    r['full_clip'] = True
    r['generation_nfe'] = STEPS
    r['disposition'] = 'SINGLE_CARD_DIAGNOSTIC_CLIP_ONLY'


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--diagnostic', required=True, action='store_true')
    parser.parse_args()
    c.check_private_runtime_root(ROOT, __file__)
    need(c.read_small(ROOT / 'launcher-started', 64, private=True) == (RUN + '\n').encode(),
         'wrong C140 marker')
    c.write_new(ROOT / 'attempt.json', json.dumps(dict(run_id=RUN, pid=os.getpid())).encode())
    signal.signal(signal.SIGTERM, c.stop_on_term)
    # Private HF caches before any model/transformers import (decode_av._target).
    for key, name in (('HF_HOME', 'hf'), ('HF_MODULES_CACHE', 'hf_modules')):
        path = ROOT / name
        need(os.environ.get(key) in (None, str(path)), 'foreign HF cache')
        path.mkdir(mode=0o700, exist_ok=False)
        need(c.private_dir(path), 'untrusted private cache')
        os.environ[key] = str(path)
    begin = time.monotonic()
    deadline = begin + LIMIT
    r = dict(run_id=RUN, request_sha256=site.REQUEST, model_hash=site.MODEL,
             admission_sha256=ADMISSION_SHA, c121_original=dict(p.PARENT),
             c123_original=dict(gate=site.OLD_GATE, receipt=site.OLD_RECEIPT,
                                walks=list(site.OLD_WALKS)),
             c135_original=dict(gate=C135_GATE, receipt=C135_RECEIPT,
                                walks=list(C135_WALKS), steps=list(C135_STEPS)),
             steps=[], actual_positive_model_returns=0, sampler_updates=0,
             completed_clips=0, full_clip=False, production_admitted=False, cuda_compared=False,
             generation_nfe=None, completed=False, phase='gate', runtime={})
    saved = {}
    complete_hashes = []

    def save(name, value):
        raw = (json.dumps(value, allow_nan=False, sort_keys=True, separators=(',', ':')) + '\n').encode()
        need(len(raw) < (1 << 20), 'oversize bounded C140 file')
        c.write_new(ROOT / (name + '.json'), raw)
        saved[name] = value
        if name.startswith('complete-step-'):
            need(name == f'complete-step-{len(complete_hashes)}', 'complete step order')
            complete_hashes.append((name, p.w.sh(raw)))
            r['complete_step_sha256'] = [h for _, h in complete_hashes]
        return p.w.sh(raw)

    def persist_partial():
        for row in r['steps']:
            detail = row.pop('inflight_walk', None)
            if detail is None:
                continue
            try:
                name = 'walk-%d' % row['index']
                row['partial_walk_file'] = name + '.json'
                row['partial_walk_sha256'] = save(name, detail)
            except Exception as inner:
                row['partial_walk'] = dict(layers_completed=len(detail.get('layers', ())),
                                           persisted=False, reason=type(inner).__name__)

    try:
        auth = guard.verified(ROOT, 'c140')
        ctrl, parent, walks123, walks135, steps135, r135 = prereqs(auth)
        r['c135_refined_sites'] = [dict(z) for z in r135['refined_sites']]
        r['execution_gate_sha256'] = c.digest(
            c.read_small(ROOT / 'execution-gate.json', 16384, private=True))
        so = c.RUNTIME / 'site/sentencepiece.libs/libgomp-dcaa4144.so.1.0.0'
        need(c.digest(c.read_small(so, 4 << 20)) == p.ref.OMP, 'wrong OpenMP')
        ctypes.CDLL(str(so), mode=ctypes.RTLD_GLOBAL)
        sys.path.insert(1, str(c.RUNTIME / 'omni'))

        def run(t, npu, lib, auth_, ctrl_, parent_, r_, save_, begin_, walks135_, steps135_):
            measure(t, npu, lib, auth_, ctrl_, parent_, r_, save_, saved, deadline, begin_,
                    walks135_, steps135_)

        with warnings.catch_warnings():
            warnings.filterwarnings('error', message=r'(?is).*(fallback|fall\s*back|not.*supported).*CPU.*')
            c.with_checked_runtime(r['runtime'], c.SDK.resolve(strict=True),
                                   lambda t, n, _p, _k, _l, lib: run(
                                       t, n, lib, auth, ctrl, parent, r, save, begin,
                                       walks135, steps135))
        need(auth() and time.monotonic() < deadline
             and r['runtime']['process_math_modes_restored'] is True
             and r['actual_positive_model_returns'] == r['sampler_updates'] == STEPS
             and r['store_closed'] is True and r['full_clip'] is True
             and r['completed_clips'] == 1 and r['generation_nfe'] == STEPS
             and r['media']['model_media_verified'] is True
             and r.get('decode_cann_pin_correction', {}).get('restored') is True
             and r['decode'].get('cann_env_sha256') == guard.CANN,
             'expired or incomplete cleanup')
        r.update(completed=True, phase='single_card_full_generation_and_native_decode_verified')
    except Exception as exc:
        try:
            persist_partial()
        except Exception as error:
            r['partial_error'] = type(error).__name__
        r.update(error_type=type(exc).__name__, error=str(exc)[:700],
                 location=[f'{Path(f.filename).name}:{f.name}:{f.lineno}'
                           for f in traceback.extract_tb(exc.__traceback__)[-8:]])
        c.write_new(ROOT / 'private-error.txt', traceback.format_exc()[-9000:].encode())
    if complete_hashes:
        r['complete_step_sha256'] = [h for _, h in complete_hashes]
    r['wall_s'] = time.monotonic() - begin
    raw = (json.dumps(r, allow_nan=False, sort_keys=True, separators=(',', ':')) + '\n').encode()
    need(len(raw) < (1 << 20), 'oversize bounded C140 receipt')
    c.write_new(ROOT / 'receipt.json', raw)
    return int(not r['completed'])


advance50 = FunctionType(
    p.advance.__code__, {**p.advance.__globals__, 'STEPS': STEPS},
    'c140_advance', p.advance.__defaults__, p.advance.__closure__)


if __name__ == '__main__':
    raise SystemExit(main())
