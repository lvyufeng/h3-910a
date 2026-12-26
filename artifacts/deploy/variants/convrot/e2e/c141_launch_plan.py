"""Controller checks for C141 (four-step lean forward). Never a lease or launch by itself."""
from pathlib import Path

if __package__:
    from . import c140_launch_plan as prior, c141_cases as c141
else:
    import c140_launch_plan as prior
    import c141_cases as c141

source = prior.source
PINS = {'c141_lean_runtime.py': 'd3e80a4b8d3118463146d032050d79506a06a81bc11507f1911ab5d20a79c238', 'c141_guard.py': '7afcc5cb17df838bc7c13c7ea4f2d21d6cf7f0ac9b3222bb0d31f0c06d910ce7', 'c141_cases.py': 'ba343193c88e1fe2b8bf031f7874c0c1c5e14ae79444961130a66796642fe9b2', 'c141_worker.py': '6a889f8796a223fa81eee526b3984ae3e9b92cb98813c3705b45c04830c1b45e', 'c141-admission.json': '64feb0b40197e5c2c23012157caeef586c563c0b01f2edb03e42875c4f4469e1'}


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
         'c141 root must be the reviewed e2e directory')
    need((c141.RUN, c141.SCOPE, c141.SECONDS, c141.MARGIN, c141.ENTRY, c141.LEASE_MINUTES)
         == ('e2e20261210c141', 'convrot_ts58_card0_c141', 2400, 2600, 'c141_worker', 480),
         'c141 constants')
    need(type(c141.comment()) is str and c141.comment().isdecimal()
         and c141.comment() != 'PENDING_COMMENT', 'c141 preregistration comment')
    base, metadata, env = prior.prepare(cases, root)
    full = c141.manifest()
    need(len(base) == 108 and len(full) == len(set(full)) == 113
         and set(full) == set(base) | set(PINS),
         'c141 manifest mismatch')
    need(len([n for n in full if n.endswith('.json')]) == 14
         and metadata == {n for n in base if n.endswith('.json')},
         'c141 JSON metadata mismatch')
    sources = dict(base)
    for name, pin in PINS.items():
        need(isinstance(pin, str) and len(pin) == 64 and set(pin) != {'P'},
             'c141 pin not final: ' + name)
        raw = source._read(source_path(root, name), 131072)
        need(source.sha(raw) == pin, 'modified c141 source: ' + name)
        sources[name] = pin
    need(set(sources) == set(full) and len(sources) == 113, 'c141 source closure mismatch')
    return {n: sources[n] for n in full}, metadata | {'c141-admission.json'}, env
