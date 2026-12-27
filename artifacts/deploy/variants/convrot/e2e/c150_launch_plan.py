"""Controller checks for C150 (attention-path step decomposition probe). Never a lease or launch by itself."""
from pathlib import Path

if __package__:
    from . import c140_launch_plan as prior, c150_cases as c150
else:
    import c140_launch_plan as prior
    import c150_cases as c150

source = prior.source
PINS = {'c141_lean_runtime.py': 'd3e80a4b8d3118463146d032050d79506a06a81bc11507f1911ab5d20a79c238', 'c150_guard.py': '7275d4ba64f321fedc23c486b629c3fbe23bfa8077ba4eecb0008d2fdc9506f4', 'c150_cases.py': 'bd011e795e9bc748e2a30b932fc5195a4dcebf878789c826f88415e6ba5369ef', 'c150-admission.json': 'f6f34fd3e75384ce3d31e0a4e7deecd916db79a5bd83b5cbafa72db1034a9f9b', 'c150_attention_worker.py': '09725b56a3234bc95e4ca402ccfff7b19e199fa15bca35ea373d33a4f83e2290'}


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
         'c150 root must be the reviewed e2e directory')
    need((c150.RUN, c150.SCOPE, c150.SECONDS, c150.MARGIN, c150.ENTRY, c150.LEASE_MINUTES)
         == ('e2e20261210c150', 'convrot_ts58_card0_c150', 2400, 2500, 'c150_attention_worker', 480),
         'c150 constants')
    need(type(c150.comment()) is str and c150.comment().isdecimal()
         and c150.comment() != 'PENDING_COMMENT', 'c150 preregistration comment')
    base, metadata, env = prior.prepare(cases, root)
    full = c150.manifest()
    need(len(base) == 108 and len(full) == len(set(full)) == 113
         and set(full) == set(base) | set(PINS),
         'c150 manifest mismatch')
    need(len([n for n in full if n.endswith('.json')]) == 14
         and metadata == {n for n in base if n.endswith('.json')},
         'c150 JSON metadata mismatch')
    sources = dict(base)
    for name, pin in PINS.items():
        need(isinstance(pin, str) and len(pin) == 64 and set(pin) != {'P'},
             'c150 pin not final: ' + name)
        raw = source._read(source_path(root, name), 131072)
        need(source.sha(raw) == pin, 'modified c150 source: ' + name)
        sources[name] = pin
    need(set(sources) == set(full) and len(sources) == 113, 'c150 source closure mismatch')
    return {n: sources[n] for n in full}, metadata | {'c150-admission.json'}, env
