"""Controller checks for C148 (single-layer tile and projection scaling probe). Never a lease or launch by itself."""
from pathlib import Path

if __package__:
    from . import c140_launch_plan as prior, c148_cases as c148
else:
    import c140_launch_plan as prior
    import c148_cases as c148

source = prior.source
PINS = {'c141_lean_runtime.py': 'd3e80a4b8d3118463146d032050d79506a06a81bc11507f1911ab5d20a79c238', 'c148_guard.py': '3189ad856379adc246e3049003e1a83806dedbc5f86da4254487ef4a6a49cf59', 'c148_cases.py': '774cdeebc82dd1e54fda4f96373548706fef20afa8ad397acb8b130bb36b8e35', 'c148-admission.json': '79eca66b1777fdab9b749964e16470e254cee826f8bde15b08653288a0077efa', 'c148_tile_worker.py': '6e47ceb02127475dfa3146400c4157938e7458d1aa959df51fe1c4f624ebda85'}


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
         'c148 root must be the reviewed e2e directory')
    need((c148.RUN, c148.SCOPE, c148.SECONDS, c148.MARGIN, c148.ENTRY, c148.LEASE_MINUTES)
         == ('e2e20261210c148', 'convrot_ts58_card0_c148', 2400, 2500, 'c148_tile_worker', 480),
         'c148 constants')
    need(type(c148.comment()) is str and c148.comment().isdecimal()
         and c148.comment() != 'PENDING_COMMENT', 'c148 preregistration comment')
    base, metadata, env = prior.prepare(cases, root)
    full = c148.manifest()
    need(len(base) == 108 and len(full) == len(set(full)) == 113
         and set(full) == set(base) | set(PINS),
         'c148 manifest mismatch')
    need(len([n for n in full if n.endswith('.json')]) == 14
         and metadata == {n for n in base if n.endswith('.json')},
         'c148 JSON metadata mismatch')
    sources = dict(base)
    for name, pin in PINS.items():
        need(isinstance(pin, str) and len(pin) == 64 and set(pin) != {'P'},
             'c148 pin not final: ' + name)
        raw = source._read(source_path(root, name), 131072)
        need(source.sha(raw) == pin, 'modified c148 source: ' + name)
        sources[name] = pin
    need(set(sources) == set(full) and len(sources) == 113, 'c148 source closure mismatch')
    return {n: sources[n] for n in full}, metadata | {'c148-admission.json'}, env
