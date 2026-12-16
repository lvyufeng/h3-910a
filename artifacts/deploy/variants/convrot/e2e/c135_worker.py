"""C135: corrected four-step native continuation with a separately reviewed refined domain certificate.

Fresh, separately registered one-shot ts-58 physical card 0 worker. Steps 0 and 1 replay the
accepted C121 chain and must reproduce its recorded rows; steps 2 and 3 use the sealed C109
dual-limb backend at all 50 layers with independent full-key references, sampled LSE and pad
poison, exactly as C123 planned. The only change from C123 is the pre-attention domain proof:
the frozen C92 certificate is called first and is never edited; where it refuses with its known
pre-launch error, the separately reviewed C134 refined partition (same 16384 limit, same
scaled-Q / live-K operands, same sealed kernels and payload) decides the bound. No FA is launched
unless a certified bound is recorded. One persistent store (10 permanent + 1 streaming slots),
native updates only, same request, weights, seed and clocks. No clip, no VAE decode, no claim
about throughput, quality, P95 or generation NFE.
"""
from __future__ import annotations
import argparse
import ctypes
import json
import os
import signal
import sys
import time
import traceback
import warnings
from pathlib import Path
from types import FunctionType

if __package__:
    from . import c123_native_prefix as p, c124_readonly_site as site
    from . import c134_refined_certificate as refined, c135_cases as cases
    from . import c135_guard as guard
else:
    import c123_native_prefix as p
    import c124_readonly_site as site
    import c134_refined_certificate as refined
    import c135_cases as cases
    import c135_guard as guard

c, need = p.c, p.need
RUN, SCOPE = cases.RUN, cases.SCOPE
ROOT = p.core.folder('c135')
LIMIT, MARGIN = cases.SECONDS, cases.MARGIN
C124_GATE = '3cc8352564646c40927717b4af7884faa7612cab87b42d6b330700efde9fc195'
C124_RECEIPT = '39f03cf173f7091b52f115b63ffa256968b2990bfd3900541a2d979331d90ca5'
C124_WALKS = ('98a7c3b48381729270f716863e26294ec77f4d22e1d29c416e272292f17725ad',
              'bd6032078d69d17dce07ad5b7096b31b278102cbaa0b61186eac669cfccd6221',
              '1bc7b874ebb31f2c7daac2f6861e270942b8c0b648ae445bfe64258cc7a748f8')
C123_GATE = '7c7ffd0133fa42d78a7e7015702280b7574bf490c5afb2548b21a6ca0e4dff31'
C123_RECEIPT = '202c0e3a4cd0cd0eb31bac1df1aa848fe3ca1545a33eaafb2d98764a25fafc68'
C123_WALKS = site.OLD_WALKS
ADMISSION = 'c135-admission.json'
C134_GATE = 'c4c6ef159afe18b906956379fbe6cbe938911e968248d8a1e3def2e33bb4257f'
C134_RECEIPT = '8fb1f6bcad355ef44ef5740c73e7690919e143599b67ca0e4f1dc5db77217782'
ADMISSION_SHA = '089d1162e601ba0f8ebe156b304e64db3c69d9979e0f016412fb1eed64a6002f'
NEW_PINS = {'c134_refined_certificate.py': 'e8a15cb8c43a51d95435e0d8aababed257cbbf57abed4c61bb39f9ed1d5f5a6e',
            'c135_guard.py': '8cfd9657a260b8001a9f9c56dfde5bfc895423b1bea397c48b596c26cf99a341',
            'c135_cases.py': '3a7faad26edc2c27247301ecb367e26ac69021891ef025887578d901270b92ba',
            ADMISSION: ADMISSION_SHA}
PLAN = dict(scope='c135-refined-domain-four-step-continuation',
            c134_gate_negative=dict(gate=C134_GATE, receipt=C134_RECEIPT, error='wrong C134 manifest'),
            request_sha256=site.REQUEST, model_hash=site.MODEL, steps=4, replay_steps=2,
            novel_backend='sealed-C109-all-50',
            certificate='c134_refined_partition_of_c92_16384',
            c121_original=dict(p.PARENT),
            c123_original=dict(gate=C123_GATE, receipt=C123_RECEIPT, walks=list(C123_WALKS)),
            c124_original=dict(gate=C124_GATE, receipt=C124_RECEIPT, walks=list(C124_WALKS)))
ROUTES = ('sealed-C79', 'sealed-C109-dual-limb', p.fused.q100.BACKEND)
CERT_RESERVE_BYTES = 512 << 20


def reviewed(raw):
    need(p.w.sh(raw) == ADMISSION_SHA and p.w.front.parse(raw) == PLAN, 'wrong C135 plan')
    return PLAN


def request_local(fn):
    need(fn in (p.w.condition, p.w.originals, p.old.load), 'unknown request helper')
    return FunctionType(fn.__code__, {**fn.__globals__, 'RUN': RUN, 'ROOT': ROOT}, fn.__name__,
                        fn.__defaults__, fn.__closure__)


def prereqs(auth):
    need(auth() is True and ROOT == Path.cwd() == Path(__file__).resolve().parent and c.private_dir(ROOT)
         and (LIMIT, MARGIN) == (2100, 2240), 'fresh C135 only')
    local = lambda name: c.read_small(ROOT / name, 16384, private=True)
    g = p.w.front.parse(local('execution-gate.json'))
    src = g['sources']
    inherited = set(cases.manifest()) - set(cases.NEW_FILES)
    need(g['run_id'] == RUN and g['scope'] == SCOPE
         and len(src) == len(cases.manifest()) == 98 and set(src) == set(cases.manifest())
         and len(inherited) == 93 and len(NEW_PINS) == 4
         and set(cases.NEW_FILES) - set(NEW_PINS) == {Path(__file__).name},
         'wrong C135 manifest')
    for name, pin in NEW_PINS.items():
        need(isinstance(pin, str) and len(pin) == 64 and src[name] == pin,
             'changed C135 source: ' + name)
    for module in (site, site.env, p, p.fused.base, p.fused.q100.wide, refined, guard, cases):
        path = Path(module.__file__).resolve()
        need(path.parent == ROOT and src[path.name] == p.w.sh(c.read_small(path, 131072, private=True)),
             'nonprivate dependency')
    need(src[Path(__file__).name] == p.w.sh(c.read_small(Path(__file__).resolve(), 131072, private=True)),
         'changed C135 worker')
    raw = lambda path: c.read_generated(path, 262144, root=path.parent)
    root134 = p.core.folder('c134')
    need(c.private_dir(root134), 'missing C134 gate-negative root')
    gb134 = c.read_small(root134 / 'execution-gate.json', 16384, private=True)
    rb134 = raw(root134 / 'receipt.json')
    need(p.w.sh(gb134) == C134_GATE and p.w.sh(rb134) == C134_RECEIPT,
         'C134 gate-negative bytes changed')
    r134 = p.w.front.parse(rb134)
    need(r134['run_id'] == 'e2e20261210c134' and r134['completed'] is False
         and r134['phase'] == 'gate' and r134['error'] == 'wrong C134 manifest'
         and r134['actual_positive_model_returns'] == r134['sampler_updates'] == 0
         and r134['completed_clips'] == 0 and r134['steps'] == [],
         'C134 gate negative changed')
    root124 = p.core.folder('c124')
    need(c.private_dir(root124), 'missing C124 root')
    gb124 = c.read_small(root124 / 'execution-gate.json', 16384, private=True)
    rb124 = raw(root124 / 'receipt.json')
    wb124 = [raw(root124 / f'walk-{j}.json') for j in range(3)]
    need(p.w.sh(gb124) == C124_GATE and p.w.sh(rb124) == C124_RECEIPT
         and tuple(p.w.sh(x) for x in wb124) == C124_WALKS, 'C124 original bytes changed')
    g124 = p.w.front.parse(gb124)
    need(len(g124['sources']) == 93 and set(g124['sources']) == inherited
         and all(src[n] == h for n, h in g124['sources'].items() if n != 'round43_cases.py'),
         'inherited C124 manifest changed')
    r124 = p.w.front.parse(rb124)
    need(r124['run_id'] == 'e2e20261210c124' and r124['completed'] is True
         and r124['phase'] == 'diagnostic_only_no_third_return' and r124['disposition'] == 'REVIEW_ONLY'
         and r124.get('error') is None and r124['request_sha256'] == site.REQUEST
         and r124['model_hash'] == site.MODEL and r124['store_closed'] is True
         and r124['actual_positive_model_returns'] == r124['sampler_updates'] == 2
         and r124['completed_clips'] == 0 and r124['production_admitted'] is False
         and r124['cuda_compared'] is False and r124['generation_nfe'] is None
         and r124['diagnostic']['attention_enqueued'] is False
         and r124['diagnostic']['all_bounds_within_limit'] is True,
         'C124 evidence not qualified')
    root123 = p.core.folder('c123')
    need(c.private_dir(root123), 'missing C123 root')
    g123, r123, walks123 = site.history(
        c.read_small(root123 / 'execution-gate.json', 16384, private=True),
        raw(root123 / 'receipt.json'), [raw(root123 / f'walk-{j}.json') for j in range(3)])
    need(len(g123['sources']) == 90 and all(
        n in src and (n == 'round43_cases.py' or src[n] == h)
        for n, h in g123['sources'].items()), 'changed C123 manifest')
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
        rb = raw(root / 'receipt.json')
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
    ctrl, request = request_local(p.w.originals)(c, auth)
    need(request == p.old.REQUEST == site.REQUEST and p.ls.bp.FULL_SHA == site.MODEL,
         'request or weights')
    p.fused.accepted109(pieces['c109'], ctrl['c100'])
    return ctrl, parent, walks123


class _FusedProxy:
    """Same C113 module, with only domain() routed through the refined certificate."""

    def __init__(self, deadline):
        self.deadline = deadline

    def __getattr__(self, name):
        return getattr(p.fused, name)

    def domain(self, op, q, k, v, n_pad, row):
        t = op.t
        need(n_pad == 2 and op.guard() and all(
            x.shape == p.core.raw.G.shape and x.device == t.device('npu:0')
            and x.dtype == t.float16 and x.is_contiguous() and bool(x.isfinite().all())
            for x in (q, k, v)), 'wrong QKV')
        s = (q * p.core.raw.q65.SCALE).contiguous()
        need(bool(s.isfinite().all()), 'nonfinite scaled Q')
        report = row['domain'] = {}

        def check():
            need(op.guard() is True and time.monotonic() < self.deadline - 15
                 and t.npu.current_device() == 0
                 and int(t.npu.current_stream().npu_stream) == op.stream,
                 'expired or changed stream')

        def prepare():
            p.ls._memory(t, CERT_RESERVE_BYTES, p.ref.RESERVE, p.ref.LIMIT)

        refined.certify(t, s, k, op.guard, report, live=p.core.L, wide=p.fused.q100.wide,
                        check=check, prepare=prepare)
        need(report.get('certified') is True, 'refined domain did not certify')
        row['score_abs_bound'] = report['cube_upper']
        return s


def local_measure(deadline):
    """Build the C123 measure/walk/attention chain with only domain() redirected."""
    proxy = _FusedProxy(deadline)
    attention = FunctionType(p.attention.__code__, {**p.attention.__globals__, 'fused': proxy},
                             'c135_attention', p.attention.__defaults__, p.attention.__closure__)
    walk = FunctionType(p.walk.__code__, {**p.walk.__globals__, 'attention': attention},
                        'c135_walk', p.walk.__defaults__, p.walk.__closure__)
    return FunctionType(p.measure.__code__,
                        {**p.measure.__globals__, 'walk': walk, 'scope': request_local},
                        'c135_measure', p.measure.__defaults__, p.measure.__closure__)


def routes(detail):
    layers = detail['layers']
    return {k: sum(z.get('backend') == k for z in layers) for k in ROUTES}


def replay_prefix(detail, expected):
    rows = detail['layers']
    need(len(rows) == len(expected['layers']) == 50
         and detail['first_input_live_sha256'] == expected['first_input_live_sha256'],
         'prefix geometry or ingress')
    for i in range(50):
        row = rows[i]
        hist = expected['layers'][i]
        need(row['index'] == i and row['successful_int8_launches'] == 52
             and row['domain']['certified'] is True and set(row) == set(hist), 'layer identity')
        p.prev.replay(row, {k: v for k, v in hist.items() if k != 'audit_s'})
    need(all(detail[k] == expected[k]
             for k in ('video', 'audio', 'final_live_sha256', 'int8_launches', 'h2d_bytes')),
         'changed complete walk')


def replay_partial(detail, expected):
    """C123 stopped before layer 49; layers 0..48 must replay and layer 49 starts at its entry."""
    rows, prior = detail['layers'], expected['layers']
    need(len(rows) == len(prior) == 50
         and detail['first_input_live_sha256'] == expected['first_input_live_sha256']
         and rows[49]['input_sha256'] == prior[49]['input_sha256'] == site.ENTRY,
         'partial prefix geometry or ingress')
    for i in range(49):
        row, hist = rows[i], prior[i]
        need(row['index'] == i and row['successful_int8_launches'] == 52
             and row['domain']['certified'] is True and set(row) == set(hist), 'layer identity')
        p.prev.replay(row, {k: v for k, v in hist.items() if k != 'audit_s'})


def verify_after(saved, walks123, r):
    need(r['actual_positive_model_returns'] == r['sampler_updates'] == 4
         and [row['index'] for row in r['steps']] == [0, 1, 2, 3]
         and r['store_closed'] is True and r['store_open_count'] == 1
         and r['head_load_count'] == 1 and r['sealed_attention_handles'] == 2
         and r['integer_registrations'] == 4 and r['final_fills'] == [1] * 10 + [4] * 40
         and r['total_step_h2d_bytes'] == 4 * p.H2D and r['total_int8_launches'] == 10400,
         'incomplete four-step series')
    for i in range(4):
        need(f'walk-{i}' in saved and len(saved[f'walk-{i}']['layers']) == 50
             and f'complete-step-{i}' in saved, 'missing walk or step record %d' % i)
    replay_prefix(saved['walk-0'], walks123[0])
    replay_prefix(saved['walk-1'], walks123[1])
    replay_partial(saved['walk-2'], walks123[2])
    entry = saved['walk-2']['layers'][49]
    need(entry['index'] == 49 and entry['input_sha256'] == site.ENTRY
         and entry['domain'].get('method') == 'refined_partition'
         and entry['domain'].get('certified') is True, 'layer 49 was not refined-certified')
    refined_sites = []
    for step in (2, 3):
        detail = saved[f'walk-{step}']
        layers = detail['layers']
        need(routes(detail) == {'sealed-C79': 0, 'sealed-C109-dual-limb': 50,
                                p.fused.q100.BACKEND: 0}, 'wrong step %d routing' % step)
        need(sum('poison_o_sha256' in z for z in layers) == 50, 'missing poison rows')
        for j, row in enumerate(layers):
            need(row['index'] == j and row['successful_int8_launches'] == 52
                 and row['domain']['certified'] is True
                 and row['poison_o_sha256'] == row['all_o_sha256']
                 and row['poison_lse_sha256'] == row['all_lse_sha256'],
                 'step %d layer %d incomplete' % (step, j))
            if row['domain'].get('method') == 'refined_partition':
                refined.verify_report(row['domain'])
                refined_sites.append(dict(
                    step=step, layer=j, method=row['domain']['method'],
                    worst_head=row['domain']['worst_head'], cube_upper=row['domain']['cube_upper'],
                    unresolved=row['domain']['unresolved']))
    need(any(s['step'] == 2 and s['layer'] == 49 for s in refined_sites)
         and all(s['unresolved'] == [] for s in refined_sites), 'refined site manifest')
    for i in (0, 1):
        need(all(row['domain'].get('method') != 'refined_partition'
                 for row in saved[f'walk-{i}']['layers']), 'step %d used refinement' % i)
    r['refined_sites'] = refined_sites


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--diagnostic', required=True, action='store_true')
    parser.parse_args()
    c.check_private_runtime_root(ROOT, __file__)
    need(c.read_small(ROOT / 'launcher-started', 64, private=True) == (RUN + '\n').encode(),
         'wrong C135 marker')
    c.write_new(ROOT / 'attempt.json', json.dumps(dict(run_id=RUN, pid=os.getpid())).encode())
    signal.signal(signal.SIGTERM, c.stop_on_term)
    begin = time.monotonic()
    deadline = begin + LIMIT
    r = dict(run_id=RUN, request_sha256=p.old.REQUEST, model_hash=site.MODEL,
             admission_sha256=ADMISSION_SHA, c121_original=dict(p.PARENT),
             c134_gate_negative=dict(gate=C134_GATE, receipt=C134_RECEIPT),
             c123_original=dict(gate=C123_GATE, receipt=C123_RECEIPT, walks=list(site.OLD_WALKS)),
             c124_original=dict(gate=C124_GATE, receipt=C124_RECEIPT, walks=list(C124_WALKS)),
             steps=[], actual_positive_model_returns=0, sampler_updates=0,
             completed_clips=0, full_clip=False, production_admitted=False, cuda_compared=False,
             generation_nfe=None, completed=False, phase='gate', runtime={})
    saved = {}

    def save(name, value):
        raw = (json.dumps(value, allow_nan=False, sort_keys=True, separators=(',', ':')) + '\n').encode()
        need(len(raw) < (1 << 20), 'oversize bounded C135 file')
        c.write_new(ROOT / (name + '.json'), raw)
        saved[name] = value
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
        auth = guard.verified(ROOT, 'c135')
        ctrl, parent, walks123 = prereqs(auth)
        r['execution_gate_sha256'] = c.digest(c.read_small(ROOT / 'execution-gate.json', 16384, private=True))
        so = c.RUNTIME / 'site/sentencepiece.libs/libgomp-dcaa4144.so.1.0.0'
        need(c.digest(c.read_small(so, 4 << 20)) == p.ref.OMP, 'wrong OpenMP')
        omp = ctypes.CDLL(str(so), mode=ctypes.RTLD_GLOBAL)
        sys.path.insert(1, str(c.RUNTIME / 'omni'))

        def run(t, npu, lib, auth_, ctrl_, parent_, walks_, r_, save_, begin_):
            local_measure(deadline)(t, npu, lib, auth_, ctrl_, parent_, r_, save_, deadline, begin_)
            verify_after(saved, walks_, r_)

        with warnings.catch_warnings():
            warnings.filterwarnings('error', message=r'(?is).*(fallback|fall\s*back|not.*supported).*CPU.*')
            c.with_checked_runtime(r['runtime'], c.SDK.resolve(strict=True),
                                   lambda t, n, _p, _k, _l, lib: run(t, n, lib, auth, ctrl, parent,
                                                                     walks123, r, save, begin))
        need(auth() and time.monotonic() < deadline
             and r['runtime']['process_math_modes_restored'] is True
             and r['actual_positive_model_returns'] == r['sampler_updates'] == 4
             and r['store_closed'] is True, 'expired or incomplete cleanup')
        r.update(completed=True, phase='verified_four_step_refined_domain_continuation',
                 disposition='REVIEW_ONLY')
    except Exception as exc:
        try:
            persist_partial()
        except Exception as error:
            r['partial_error'] = type(error).__name__
        r.update(error_type=type(exc).__name__, error=str(exc)[:700],
                 location=[f'{Path(f.filename).name}:{f.name}:{f.lineno}'
                           for f in traceback.extract_tb(exc.__traceback__)[-8:]])
        c.write_new(ROOT / 'private-error.txt', traceback.format_exc()[-9000:].encode())
    r['wall_s'] = time.monotonic() - begin
    raw = (json.dumps(r, allow_nan=False, sort_keys=True, separators=(',', ':')) + '\n').encode()
    need(len(raw) < 262144, 'oversize C135 receipt')
    c.write_new(ROOT / 'receipt.json', raw)
    return int(not r['completed'])


if __name__ == '__main__':
    raise SystemExit(main())
