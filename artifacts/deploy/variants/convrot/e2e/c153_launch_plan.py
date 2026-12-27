"""Controller checks for C153 (four-step lean candidate without the redundant scaled-Q check). Never a lease or launch by itself."""
from pathlib import Path

if __package__:
    from . import c140_launch_plan as prior, c153_cases as c153
else:
    import c140_launch_plan as prior
    import c153_cases as c153

source = prior.source
PINS = {'c141_lean_runtime.py': 'd3e80a4b8d3118463146d032050d79506a06a81bc11507f1911ab5d20a79c238', 'c153_guard.py': 'c69d4a92ea60c9de3543622d97447bd203143aeecaf141ec3d3183f13701cbda', 'c153_cases.py': 'eb607659c42dce89a5e6081d8f345fd936691bebc835f50164d260c8e9e711ef', 'c153-admission.json': '22b496bdb89a7faa10200da39092b5d1d895d9859d53516b57398e0276819060', 'c153_worker.py': 'f1e3a80d3e3f07ffa840b0ad06d2438f04cd8a3fa4536747516685f836956ed0'}


def source_path(root, name):
    root = Path(root)
    if name == 'vae_decode_r124.py':
        return root.parents[3] / 'diagnostics/round124/NPU_vae_before124.py'
    if name == 'component-identities-323.json':
        return root.parents[1] / 'fastvideo/release_metadata/component-identities-323.json'
    p = root / name
    return p if p.is_file() else root.parent / name


def prepare(cases, root):
    root = Path(root)
    need = source.need
    need(root.is_absolute() and root.resolve() == Path(source.__file__).resolve().parent,
         'c153 root must be the reviewed e2e directory')
    need((c153.RUN, c153.SCOPE, c153.SECONDS, c153.MARGIN, c153.ENTRY, c153.LEASE_MINUTES)
         == ('e2e20261210c153', 'convrot_ts58_card0_c153', 2400, 2600, 'c153_worker', 480),
         'c153 constants')
    need(type(c153.comment()) is str and c153.comment().isdecimal()
         and c153.comment() != 'PENDING_COMMENT', 'c153 preregistration comment')
    base, metadata, env = prior.prepare(cases, root)
    full = c153.manifest()
    need(len(base) == 108 and len(full) == len(set(full)) == 113
         and set(full) == set(base) | set(PINS),
         'c153 manifest mismatch')
    need(len([n for n in full if n.endswith('.json')]) == 14
         and metadata == {n for n in base if n.endswith('.json')},
         'c153 JSON metadata mismatch')
    sources = dict(base)
    for name, pin in PINS.items():
        need(isinstance(pin, str) and len(pin) == 64 and set(pin) != {'P'},
             'c153 pin not final: ' + name)
        raw = source._read(source_path(root, name), 131072)
        need(source.sha(raw) == pin, 'modified c153 source: ' + name)
        sources[name] = pin
    need(set(sources) == set(full) and len(sources) == 113, 'c153 source closure mismatch')
    gate140 = source._object(source._read(root / 'c140_readback_20261224/execution-gate.json', 1 << 20))
    changed = {n for n, h in gate140['sources'].items() if sources.get(n) != h}
    need(not changed, 'C153 must not modify any inherited source: %r' % sorted(changed))
    return {n: sources[n] for n in full}, metadata | {'c153-admission.json'}, env
