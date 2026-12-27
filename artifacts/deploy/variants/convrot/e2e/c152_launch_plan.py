"""Controller checks for C152 (validated finiteness guard and faithful A/B probe). Never a lease or launch by itself."""
from pathlib import Path

if __package__:
    from . import c140_launch_plan as prior, c152_cases as c152
else:
    import c140_launch_plan as prior
    import c152_cases as c152

source = prior.source
PINS = {'c141_lean_runtime.py': 'd3e80a4b8d3118463146d032050d79506a06a81bc11507f1911ab5d20a79c238', 'c152_guard.py': 'a1983192abc419a5412495c8a6ba4587cf2b0c93b660b44ba92218fec0867b76', 'c152_cases.py': '2099dc4a0dc31b3086dfb05ca280bc1c449981885da985be636b840df5da6726', 'c152-admission.json': '714430da793bf514a655e1abb111c649fd09086f5c73dd7e6829cda4ce2693b3', 'c152_validate_worker.py': '5848a8a48b05c2585520c05eb7a270cf75d6fb1e4236cb98844c2034a9eb6130'}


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
         'c152 root must be the reviewed e2e directory')
    need((c152.RUN, c152.SCOPE, c152.SECONDS, c152.MARGIN, c152.ENTRY, c152.LEASE_MINUTES)
         == ('e2e20261210c152', 'convrot_ts58_card0_c152', 2400, 2500, 'c152_validate_worker', 480),
         'c152 constants')
    need(type(c152.comment()) is str and c152.comment().isdecimal()
         and c152.comment() != 'PENDING_COMMENT', 'c152 preregistration comment')
    base, metadata, env = prior.prepare(cases, root)
    full = c152.manifest()
    need(len(base) == 108 and len(full) == len(set(full)) == 113
         and set(full) == set(base) | set(PINS),
         'c152 manifest mismatch')
    need(len([n for n in full if n.endswith('.json')]) == 14
         and metadata == {n for n in base if n.endswith('.json')},
         'c152 JSON metadata mismatch')
    sources = dict(base)
    for name, pin in PINS.items():
        need(isinstance(pin, str) and len(pin) == 64 and set(pin) != {'P'},
             'c152 pin not final: ' + name)
        raw = source._read(source_path(root, name), 131072)
        need(source.sha(raw) == pin, 'modified c152 source: ' + name)
        sources[name] = pin
    need(set(sources) == set(full) and len(sources) == 113, 'c152 source closure mismatch')
    return {n: sources[n] for n in full}, metadata | {'c152-admission.json'}, env
