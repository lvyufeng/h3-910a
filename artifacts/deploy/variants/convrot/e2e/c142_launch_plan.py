"""Controller checks for C142 (fifty-step lean + host cache + native AV decode). Never a lease or launch by itself."""
from pathlib import Path

if __package__:
    from . import c140_launch_plan as prior, c142_cases as c142
else:
    import c140_launch_plan as prior
    import c142_cases as c142

source = prior.source
PINS = {'c141_lean_runtime.py': 'd3e80a4b8d3118463146d032050d79506a06a81bc11507f1911ab5d20a79c238', 'c142_guard.py': 'fe3059cf3be148f73cae3ec6b21468e43794bccb0c93b5d732e7681c4a3687ba', 'c142_cases.py': 'f0730356c6c9fa238e9de1b56594619fe96b608faf35dc2ad80ee82d4712c746', 'c142_worker.py': '5e99ac4643b88d59df4da9d66dc9ec445275e99a631c3cc97be06b25dfb39b92', 'c142-admission.json': '03a82522cc122b2367c8b435a95f8dfca7246c534601f93f307e8a0668f4328f'}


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
         'c142 root must be the reviewed e2e directory')
    need((c142.RUN, c142.SCOPE, c142.SECONDS, c142.MARGIN, c142.ENTRY, c142.LEASE_MINUTES)
         == ('e2e20261210c142', 'convrot_ts58_card0_c142', 14400, 14600, 'c142_worker', 480),
         'c142 constants')
    need(type(c142.comment()) is str and c142.comment().isdecimal()
         and c142.comment() != 'PENDING_COMMENT', 'c142 preregistration comment')
    base, metadata, env = prior.prepare(cases, root)
    full = c142.manifest()
    need(len(base) == 108 and len(full) == len(set(full)) == 113
         and set(full) == set(base) | set(PINS),
         'c142 manifest mismatch')
    need(len([n for n in full if n.endswith('.json')]) == 14
         and metadata == {n for n in base if n.endswith('.json')},
         'c142 JSON metadata mismatch')
    sources = dict(base)
    for name, pin in PINS.items():
        need(isinstance(pin, str) and len(pin) == 64 and set(pin) != {'P'},
             'c142 pin not final: ' + name)
        raw = source._read(source_path(root, name), 131072)
        need(source.sha(raw) == pin, 'modified c142 source: ' + name)
        sources[name] = pin
    need(set(sources) == set(full) and len(sources) == 113, 'c142 source closure mismatch')
    return {n: sources[n] for n in full}, metadata | {'c142-admission.json'}, env
