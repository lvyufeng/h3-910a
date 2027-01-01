"""Controller checks for C168 (fifty-step lean + native AV decode with the C167 fused activation TIK kernel and fa_next v6). Never a lease or launch by itself."""
from pathlib import Path

if __package__:
    from . import c140_launch_plan as prior, c168_cases as c168
else:
    import c140_launch_plan as prior
    import c168_cases as c168

source = prior.source
PINS = {'c141_lean_runtime.py': 'd3e80a4b8d3118463146d032050d79506a06a81bc11507f1911ab5d20a79c238', 'fa_next_kernel.py': '9d98cdca61b6b2f67bf8ae3203e8f456870e3f50729bcae0315d922281eebe6c', 'fa_next_v6_kernel.py': '887e7fec0d1a0329f00c92b7bc9929cc9732ca26992998494eb499aedac87d0e', 'c167_activation.py': 'de1f8fde2fb4ae42de04f413156c13471219b30fbfd777c5b97fb24162600b2d', 'c168_guard.py': '6edeed449a0d4a05991a1fdb4c2548cb43eb009a3e9306582b66ceb496cd5d70', 'c168_cases.py': 'b712eadffdd76ee85d1741f55d3fbacd95b75da84dea8b90be426c3fa1ba3b8d', 'c168_worker.py': 'caf54243b6a61ad8f3a12193b525a4a2aba2f8acf06c984eb34819bd2121fc82', 'c168-admission.json': '16e28071a715686b89d91c7288cf91b9682a9248277fa13cf347bafd7b3755d4'}


def source_path(root, name):
    root = Path(root)
    if name == 'vae_decode_r124.py':
        return root.parents[3] / 'diagnostics/round124/NPU_vae_before124.py'
    if name == 'component-identities-323.json':
        return root.parents[1] / 'fastvideo/release_metadata/component-identities-323.json'
    if name == 'fa_next_kernel.py':
        return root.parent / 'fa_next' / 'fa_next_kernel.py'
    if name == 'fa_next_v6_kernel.py':
        return root.parent / 'fa_next' / 'fa_next_v6_kernel.py'
    p = root / name
    return p if p.is_file() else root.parent / name


def prepare(cases, root):
    root = Path(root)
    need = source.need
    need(root.is_absolute() and root.resolve() == Path(source.__file__).resolve().parent,
         'c168 root must be the reviewed e2e directory')
    need((c168.RUN, c168.SCOPE, c168.SECONDS, c168.MARGIN, c168.ENTRY, c168.LEASE_MINUTES)
         == ('e2e20261210c168', 'convrot_ts58_card0_c168', 14400, 14600, 'c168_worker', 480),
         'c168 constants')
    need((c168.KEY, c168.STEPS, c168.USE_CACHE, c168.DO_DECODE)
         == ('c168', 50, True, True), 'c168 scope constants')
    need(c168.PHASE == 'fifty_step_lean_fused_activation_tik_fa_next_v6', 'c168 phase')
    need(type(c168.comment()) is str and c168.comment().isdecimal()
         and c168.comment() != 'PENDING_COMMENT', 'c168 preregistration comment')
    need(c168.comment() == '8273552598', 'c168 registration comment changed')
    base, metadata, env = prior.prepare(cases, root)
    full = c168.manifest()
    need(len(base) == 108 and len(full) == len(set(full)) == 116
         and set(full) == set(base) | set(PINS),
         'c168 manifest mismatch')
    need(len([n for n in full if n.endswith('.json')]) == 14
         and metadata == {n for n in base if n.endswith('.json')},
         'c168 JSON metadata mismatch')
    sources = dict(base)
    for name, pin in PINS.items():
        need(isinstance(pin, str) and len(pin) == 64 and set(pin) != {'P'},
             'c168 pin not final: ' + name)
        raw = source._read(source_path(root, name), 131072)
        need(source.sha(raw) == pin, 'modified c168 source: ' + name)
        sources[name] = pin
    need(set(sources) == set(full) and len(sources) == 116, 'c168 source closure mismatch')
    return {n: sources[n] for n in full}, metadata | {'c168-admission.json'}, env
