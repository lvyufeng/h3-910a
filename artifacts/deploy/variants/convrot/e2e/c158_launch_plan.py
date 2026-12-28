"""Controller checks for C155 (four-step lean cache with both verified candidates). Never a lease or launch by itself."""
from pathlib import Path

if __package__:
    from . import c140_launch_plan as prior, c158_cases as c158
else:
    import c140_launch_plan as prior
    import c158_cases as c158

source = prior.source
PINS = {'c141_lean_runtime.py': 'd3e80a4b8d3118463146d032050d79506a06a81bc11507f1911ab5d20a79c238', 'c158_guard.py': 'afc009363b2e15637d2b500ac500a33034fc32e31d62e96ba232ca0ab8cdf949', 'c158_cases.py': '51227a62b025b0aa9a00ad87fe9c1d14c1858331ea6d2e358116009eff800093', 'c158-admission.json': '5f1fff32c9c021c8af7a541984a2f7212a42cbcad6d48ed9594d9a127856d181', 'c158_worker.py': '430159779e9e9f822aacd29dfd03eccfc0c7d51e638fe17f1f109c3d34886c03'}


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
         'c158 root must be the reviewed e2e directory')
    need((c158.RUN, c158.SCOPE, c158.SECONDS, c158.MARGIN, c158.ENTRY, c158.LEASE_MINUTES)
         == ('e2e20261210c158', 'convrot_ts58_card0_c158', 2400, 2600, 'c158_worker', 480),
         'c158 constants')
    need(type(c158.comment()) is str and c158.comment().isdecimal()
         and c158.comment() != 'PENDING_COMMENT', 'c158 preregistration comment')
    base, metadata, env = prior.prepare(cases, root)
    full = c158.manifest()
    need(len(base) == 108 and len(full) == len(set(full)) == 113
         and set(full) == set(base) | set(PINS),
         'c158 manifest mismatch')
    need(len([n for n in full if n.endswith('.json')]) == 14
         and metadata == {n for n in base if n.endswith('.json')},
         'c158 JSON metadata mismatch')
    sources = dict(base)
    for name, pin in PINS.items():
        need(isinstance(pin, str) and len(pin) == 64 and set(pin) != {'P'},
             'c158 pin not final: ' + name)
        raw = source._read(source_path(root, name), 131072)
        need(source.sha(raw) == pin, 'modified c158 source: ' + name)
        sources[name] = pin
    need(set(sources) == set(full) and len(sources) == 113, 'c158 source closure mismatch')
    return {n: sources[n] for n in full}, metadata | {'c158-admission.json'}, env
