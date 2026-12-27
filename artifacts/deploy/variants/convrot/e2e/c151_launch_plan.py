"""Controller checks for C151 (cheap finiteness guard candidate probe). Never a lease or launch by itself."""
from pathlib import Path

if __package__:
    from . import c140_launch_plan as prior, c151_cases as c151
else:
    import c140_launch_plan as prior
    import c151_cases as c151

source = prior.source
PINS = {'c141_lean_runtime.py': 'd3e80a4b8d3118463146d032050d79506a06a81bc11507f1911ab5d20a79c238', 'c151_guard.py': '6035e2b3312d8225c76c81e18264087a64a464a52e4386e4bb64289e1f0da228', 'c151_cases.py': '6bf8a45f0fc4892556f49eaa338d5c911d93649bf477abd8c5acd08800de427c', 'c151-admission.json': 'ee93009fd238f2f1457a4c4d845c45a6d4d28ae8dff132f7a0b164457506232b', 'c151_guard_worker.py': 'd03c15b89dc4f577bb83ce81be5ffb984c61cae77ad3bf36a6670b7f2d475f53'}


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
         'c151 root must be the reviewed e2e directory')
    need((c151.RUN, c151.SCOPE, c151.SECONDS, c151.MARGIN, c151.ENTRY, c151.LEASE_MINUTES)
         == ('e2e20261210c151', 'convrot_ts58_card0_c151', 2400, 2500, 'c151_guard_worker', 480),
         'c151 constants')
    need(type(c151.comment()) is str and c151.comment().isdecimal()
         and c151.comment() != 'PENDING_COMMENT', 'c151 preregistration comment')
    base, metadata, env = prior.prepare(cases, root)
    full = c151.manifest()
    need(len(base) == 108 and len(full) == len(set(full)) == 113
         and set(full) == set(base) | set(PINS),
         'c151 manifest mismatch')
    need(len([n for n in full if n.endswith('.json')]) == 14
         and metadata == {n for n in base if n.endswith('.json')},
         'c151 JSON metadata mismatch')
    sources = dict(base)
    for name, pin in PINS.items():
        need(isinstance(pin, str) and len(pin) == 64 and set(pin) != {'P'},
             'c151 pin not final: ' + name)
        raw = source._read(source_path(root, name), 131072)
        need(source.sha(raw) == pin, 'modified c151 source: ' + name)
        sources[name] = pin
    need(set(sources) == set(full) and len(sources) == 113, 'c151 source closure mismatch')
    return {n: sources[n] for n in full}, metadata | {'c151-admission.json'}, env
