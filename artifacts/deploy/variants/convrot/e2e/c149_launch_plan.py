"""Controller checks for C149 (projection-step and block decomposition probe). Never a lease or launch by itself."""
from pathlib import Path

if __package__:
    from . import c140_launch_plan as prior, c149_cases as c149
else:
    import c140_launch_plan as prior
    import c149_cases as c149

source = prior.source
PINS = {'c141_lean_runtime.py': 'd3e80a4b8d3118463146d032050d79506a06a81bc11507f1911ab5d20a79c238', 'c149_guard.py': '29b28fd3c16f1ddba1aa6f3ffaa5bc3097b5f0dc4333e17d92b96f233962df52', 'c149_cases.py': '685ff0a6bbe871d126b6354bd883933a8f15947f7cb46117f7d18fc265629a10', 'c149-admission.json': 'a0181ee2ddd6da3149c265d9c2ff35a65349482a50af679f85202cbd2b1e10a9', 'c149_profile_worker.py': '5a93153ff8af45d60f7be0d4c4ffea0b10d4e7c3eb6bfcaca0f1aef2766c1756'}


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
         'c149 root must be the reviewed e2e directory')
    need((c149.RUN, c149.SCOPE, c149.SECONDS, c149.MARGIN, c149.ENTRY, c149.LEASE_MINUTES)
         == ('e2e20261210c149', 'convrot_ts58_card0_c149', 2400, 2500, 'c149_profile_worker', 480),
         'c149 constants')
    need(type(c149.comment()) is str and c149.comment().isdecimal()
         and c149.comment() != 'PENDING_COMMENT', 'c149 preregistration comment')
    base, metadata, env = prior.prepare(cases, root)
    full = c149.manifest()
    need(len(base) == 108 and len(full) == len(set(full)) == 113
         and set(full) == set(base) | set(PINS),
         'c149 manifest mismatch')
    need(len([n for n in full if n.endswith('.json')]) == 14
         and metadata == {n for n in base if n.endswith('.json')},
         'c149 JSON metadata mismatch')
    sources = dict(base)
    for name, pin in PINS.items():
        need(isinstance(pin, str) and len(pin) == 64 and set(pin) != {'P'},
             'c149 pin not final: ' + name)
        raw = source._read(source_path(root, name), 131072)
        need(source.sha(raw) == pin, 'modified c149 source: ' + name)
        sources[name] = pin
    need(set(sources) == set(full) and len(sources) == 113, 'c149 source closure mismatch')
    return {n: sources[n] for n in full}, metadata | {'c149-admission.json'}, env
