"""Controller checks for C144 (native video VAE decode determinism probe). Never a lease or launch by itself."""
from pathlib import Path

if __package__:
    from . import c140_launch_plan as prior, c144_cases as c144
else:
    import c140_launch_plan as prior
    import c144_cases as c144

source = prior.source
PINS = {'c141_lean_runtime.py': 'd3e80a4b8d3118463146d032050d79506a06a81bc11507f1911ab5d20a79c238', 'c144_guard.py': '2620e05485d8b22965dfa3d4e0fc29d6780bd948dae80b3b8f3537b679c9cc60', 'c144_cases.py': '721744e25a158fff384ffd58f44cad05186bd52ba94a56a11ee6c18db6d145cd', 'c144_probe_worker.py': '3f0e6241349c4d180408496622a09b1f5a560155b4b9b7cab1e3b78bfec42bcc', 'c144-admission.json': 'f0e939fa73a5bb2a98ddd8dc71daeb0af592e5982131522e7c7c51aa5feadc03'}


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
         'c144 root must be the reviewed e2e directory')
    need((c144.RUN, c144.SCOPE, c144.SECONDS, c144.MARGIN, c144.ENTRY, c144.LEASE_MINUTES)
         == ('e2e20261210c144', 'convrot_ts58_card0_c144', 2400, 2500, 'c144_probe_worker', 480),
         'c144 constants')
    need(type(c144.comment()) is str and c144.comment().isdecimal()
         and c144.comment() != 'PENDING_COMMENT', 'c144 preregistration comment')
    base, metadata, env = prior.prepare(cases, root)
    full = c144.manifest()
    need(len(base) == 108 and len(full) == len(set(full)) == 113
         and set(full) == set(base) | set(PINS),
         'c144 manifest mismatch')
    need(len([n for n in full if n.endswith('.json')]) == 14
         and metadata == {n for n in base if n.endswith('.json')},
         'c144 JSON metadata mismatch')
    sources = dict(base)
    for name, pin in PINS.items():
        need(isinstance(pin, str) and len(pin) == 64 and set(pin) != {'P'},
             'c144 pin not final: ' + name)
        raw = source._read(source_path(root, name), 131072)
        need(source.sha(raw) == pin, 'modified c144 source: ' + name)
        sources[name] = pin
    need(set(sources) == set(full) and len(sources) == 113, 'c144 source closure mismatch')
    return {n: sources[n] for n in full}, metadata | {'c144-admission.json'}, env
