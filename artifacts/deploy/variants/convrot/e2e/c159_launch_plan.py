"""Controller checks for C155 (four-step lean cache with both verified candidates). Never a lease or launch by itself."""
from pathlib import Path

if __package__:
    from . import c140_launch_plan as prior, c159_cases as c159
else:
    import c140_launch_plan as prior
    import c159_cases as c159

source = prior.source
PINS = {'c141_lean_runtime.py': 'd3e80a4b8d3118463146d032050d79506a06a81bc11507f1911ab5d20a79c238', 'c159_guard.py': '79ed01d3c914a9cc897d87a8ca15af6216e811954e05c5464a256a0d793117eb', 'c159_cases.py': '8ae73b6231dff994a4d2b9e6fe3bd18b0e8fac311d3312ce6d4783aab89c4365', 'c159-admission.json': 'eb6df2c67f9849cba217c2de21034ce6298cbe25b9f5d41ccc354ce268f6b7d4', 'c159_worker.py': 'd0ab8c8d14ea1cd38da57676cc55486c80c27161aff3f97657b56b4c0833887c'}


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
         'c159 root must be the reviewed e2e directory')
    need((c159.RUN, c159.SCOPE, c159.SECONDS, c159.MARGIN, c159.ENTRY, c159.LEASE_MINUTES)
         == ('e2e20261210c159', 'convrot_ts58_card0_c159', 2400, 2600, 'c159_worker', 480),
         'c159 constants')
    need(type(c159.comment()) is str and c159.comment().isdecimal()
         and c159.comment() != 'PENDING_COMMENT', 'c159 preregistration comment')
    base, metadata, env = prior.prepare(cases, root)
    full = c159.manifest()
    need(len(base) == 108 and len(full) == len(set(full)) == 113
         and set(full) == set(base) | set(PINS),
         'c159 manifest mismatch')
    need(len([n for n in full if n.endswith('.json')]) == 14
         and metadata == {n for n in base if n.endswith('.json')},
         'c159 JSON metadata mismatch')
    sources = dict(base)
    for name, pin in PINS.items():
        need(isinstance(pin, str) and len(pin) == 64 and set(pin) != {'P'},
             'c159 pin not final: ' + name)
        raw = source._read(source_path(root, name), 131072)
        need(source.sha(raw) == pin, 'modified c159 source: ' + name)
        sources[name] = pin
    need(set(sources) == set(full) and len(sources) == 113, 'c159 source closure mismatch')
    return {n: sources[n] for n in full}, metadata | {'c159-admission.json'}, env
