"""Controller checks for C143 (repeat fifty-step lean + host cache + native AV decode). Never a lease or launch by itself."""
from pathlib import Path

if __package__:
    from . import c140_launch_plan as prior, c143_cases as c143
else:
    import c140_launch_plan as prior
    import c143_cases as c143

source = prior.source
PINS = {'c141_lean_runtime.py': 'd3e80a4b8d3118463146d032050d79506a06a81bc11507f1911ab5d20a79c238', 'c143_guard.py': 'f6fe5fc670df60ed2ad17e7bcbe79a669a0549e575f22cbf89f633a5bf4bbfb8', 'c143_cases.py': 'b0b17dd72321c345c7b023f31b4a0fe5c1b46744f09ab5cfd65a4a5c2c79e21c', 'c143_worker.py': '68d3e2391c542adc985a9c86a8a1f0386445a189b9a2171f644d3a096990ab5f', 'c143-admission.json': 'd2946b09894aa2614e2e695958758d28cc4e1a5dd30d3c824780994e46e98b62'}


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
         'c143 root must be the reviewed e2e directory')
    need((c143.RUN, c143.SCOPE, c143.SECONDS, c143.MARGIN, c143.ENTRY, c143.LEASE_MINUTES)
         == ('e2e20261210c143', 'convrot_ts58_card0_c143', 14400, 14600, 'c143_worker', 480),
         'c143 constants')
    need(type(c143.comment()) is str and c143.comment().isdecimal()
         and c143.comment() != 'PENDING_COMMENT', 'c143 preregistration comment')
    base, metadata, env = prior.prepare(cases, root)
    full = c143.manifest()
    need(len(base) == 108 and len(full) == len(set(full)) == 113
         and set(full) == set(base) | set(PINS),
         'c143 manifest mismatch')
    need(len([n for n in full if n.endswith('.json')]) == 14
         and metadata == {n for n in base if n.endswith('.json')},
         'c143 JSON metadata mismatch')
    sources = dict(base)
    for name, pin in PINS.items():
        need(isinstance(pin, str) and len(pin) == 64 and set(pin) != {'P'},
             'c143 pin not final: ' + name)
        raw = source._read(source_path(root, name), 131072)
        need(source.sha(raw) == pin, 'modified c143 source: ' + name)
        sources[name] = pin
    need(set(sources) == set(full) and len(sources) == 113, 'c143 source closure mismatch')
    return {n: sources[n] for n in full}, metadata | {'c143-admission.json'}, env
