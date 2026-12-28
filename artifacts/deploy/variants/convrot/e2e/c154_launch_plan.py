"""Controller checks for C154 (cache transfer copy elimination probe). Never a lease or launch by itself."""
from pathlib import Path

if __package__:
    from . import c140_launch_plan as prior, c154_cases as c154
else:
    import c140_launch_plan as prior
    import c154_cases as c154

source = prior.source
PINS = {'c141_lean_runtime.py': 'd3e80a4b8d3118463146d032050d79506a06a81bc11507f1911ab5d20a79c238', 'c154_guard.py': '8510673aa07ec49ac1140d360a3bd0adeea262ac63ececaea392522d3025928f', 'c154_cases.py': '2c64633ead6530051941e242eee85edeaf42465a0f3a4198ce4372425b7f99a1', 'c154-admission.json': 'd3d21f8524047c83bec4f3de8c0648191233aa65696fccea8521fc20f4d45ad6', 'c154_transfer_worker.py': 'e5fedbc224922f01a86879a99e7a6aca7b3cd383fc81d3209cd2a9386e51468e'}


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
         'c154 root must be the reviewed e2e directory')
    need((c154.RUN, c154.SCOPE, c154.SECONDS, c154.MARGIN, c154.ENTRY, c154.LEASE_MINUTES)
         == ('e2e20261210c154', 'convrot_ts58_card0_c154', 2400, 2500, 'c154_transfer_worker', 480),
         'c154 constants')
    need(type(c154.comment()) is str and c154.comment().isdecimal()
         and c154.comment() != 'PENDING_COMMENT', 'c154 preregistration comment')
    base, metadata, env = prior.prepare(cases, root)
    full = c154.manifest()
    need(len(base) == 108 and len(full) == len(set(full)) == 113
         and set(full) == set(base) | set(PINS),
         'c154 manifest mismatch')
    need(len([n for n in full if n.endswith('.json')]) == 14
         and metadata == {n for n in base if n.endswith('.json')},
         'c154 JSON metadata mismatch')
    sources = dict(base)
    for name, pin in PINS.items():
        need(isinstance(pin, str) and len(pin) == 64 and set(pin) != {'P'},
             'c154 pin not final: ' + name)
        raw = source._read(source_path(root, name), 131072)
        need(source.sha(raw) == pin, 'modified c154 source: ' + name)
        sources[name] = pin
    need(set(sources) == set(full) and len(sources) == 113, 'c154 source closure mismatch')
    return {n: sources[n] for n in full}, metadata | {'c154-admission.json'}, env
