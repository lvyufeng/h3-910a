"""Controller checks for C145 (corrected native video VAE decode determinism probe). Never a lease or launch by itself."""
from pathlib import Path

if __package__:
    from . import c140_launch_plan as prior, c145_cases as c145
else:
    import c140_launch_plan as prior
    import c145_cases as c145

source = prior.source
PINS = {'c141_lean_runtime.py': 'd3e80a4b8d3118463146d032050d79506a06a81bc11507f1911ab5d20a79c238', 'c145_guard.py': '3bf3654b5328f8af7b6ca6f622fcf2e0c9578d9f849f10162fae061cfdb09b5b', 'c145_cases.py': 'b07a81246618e52c46c95cd2493550294778bd34842f36942752856b2feba3df', 'c145_probe_worker.py': '375f1b405ce5228144dff1167114a4e3ab4582353b0627da16a69ea9e58dd3d7', 'c145-admission.json': 'bf74bb617883acdcd6721f645559ffd2a8a182ea63a40ffa86ff0f537adf148d'}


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
         'c145 root must be the reviewed e2e directory')
    need((c145.RUN, c145.SCOPE, c145.SECONDS, c145.MARGIN, c145.ENTRY, c145.LEASE_MINUTES)
         == ('e2e20261210c145', 'convrot_ts58_card0_c145', 2400, 2500, 'c145_probe_worker', 480),
         'c145 constants')
    need(type(c145.comment()) is str and c145.comment().isdecimal()
         and c145.comment() != 'PENDING_COMMENT', 'c145 preregistration comment')
    base, metadata, env = prior.prepare(cases, root)
    full = c145.manifest()
    need(len(base) == 108 and len(full) == len(set(full)) == 113
         and set(full) == set(base) | set(PINS),
         'c145 manifest mismatch')
    need(len([n for n in full if n.endswith('.json')]) == 14
         and metadata == {n for n in base if n.endswith('.json')},
         'c145 JSON metadata mismatch')
    sources = dict(base)
    for name, pin in PINS.items():
        need(isinstance(pin, str) and len(pin) == 64 and set(pin) != {'P'},
             'c145 pin not final: ' + name)
        raw = source._read(source_path(root, name), 131072)
        need(source.sha(raw) == pin, 'modified c145 source: ' + name)
        sources[name] = pin
    need(set(sources) == set(full) and len(sources) == 113, 'c145 source closure mismatch')
    return {n: sources[n] for n in full}, metadata | {'c145-admission.json'}, env
