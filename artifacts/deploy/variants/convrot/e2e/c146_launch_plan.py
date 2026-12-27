"""Controller checks for C146 (second-corrected native video VAE decode determinism probe). Never a lease or launch by itself."""
from pathlib import Path

if __package__:
    from . import c140_launch_plan as prior, c146_cases as c146
else:
    import c140_launch_plan as prior
    import c146_cases as c146

source = prior.source
PINS = {'c141_lean_runtime.py': 'd3e80a4b8d3118463146d032050d79506a06a81bc11507f1911ab5d20a79c238', 'c146_guard.py': 'd0a51db4b8f5c8b9e8e396b47b9e3a076caa163ab7192d4676b76fc47218b716', 'c146_cases.py': '69c0e376cab1af27281f3e2f9baa1f9827acc5c2665093441e7d6a177ece012c', 'c146_probe_worker.py': '821edcdc432dca58ec3ab8d65a210787c4e402b95f1e362073461ec1cea07bf7', 'c146-admission.json': '10a00eeedef782708abd1e0ea63b4c8584098320bfe60224236668413861b066'}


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
         'c146 root must be the reviewed e2e directory')
    need((c146.RUN, c146.SCOPE, c146.SECONDS, c146.MARGIN, c146.ENTRY, c146.LEASE_MINUTES)
         == ('e2e20261210c146', 'convrot_ts58_card0_c146', 2400, 2500, 'c146_probe_worker', 480),
         'c146 constants')
    need(type(c146.comment()) is str and c146.comment().isdecimal()
         and c146.comment() != 'PENDING_COMMENT', 'c146 preregistration comment')
    base, metadata, env = prior.prepare(cases, root)
    full = c146.manifest()
    need(len(base) == 108 and len(full) == len(set(full)) == 113
         and set(full) == set(base) | set(PINS),
         'c146 manifest mismatch')
    need(len([n for n in full if n.endswith('.json')]) == 14
         and metadata == {n for n in base if n.endswith('.json')},
         'c146 JSON metadata mismatch')
    sources = dict(base)
    for name, pin in PINS.items():
        need(isinstance(pin, str) and len(pin) == 64 and set(pin) != {'P'},
             'c146 pin not final: ' + name)
        raw = source._read(source_path(root, name), 131072)
        need(source.sha(raw) == pin, 'modified c146 source: ' + name)
        sources[name] = pin
    need(set(sources) == set(full) and len(sources) == 113, 'c146 source closure mismatch')
    return {n: sources[n] for n in full}, metadata | {'c146-admission.json'}, env
