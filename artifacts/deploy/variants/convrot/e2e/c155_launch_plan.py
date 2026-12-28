"""Controller checks for C155 (four-step lean cache with both verified candidates). Never a lease or launch by itself."""
from pathlib import Path

if __package__:
    from . import c140_launch_plan as prior, c155_cases as c155
else:
    import c140_launch_plan as prior
    import c155_cases as c155

source = prior.source
PINS = {'c141_lean_runtime.py': 'd3e80a4b8d3118463146d032050d79506a06a81bc11507f1911ab5d20a79c238', 'c155_guard.py': '3fa7fe54ae1a2f1ff6ab93970034ebdb57303add3f9a805a4ce50038304f2bfb', 'c155_cases.py': '61aedd82fc7becdb3dcd65a2c7c626c75329005f628147874e54b7dd65122a7b', 'c155-admission.json': 'eb1849f1c56cc70e3a5faf2200e9bd988edb6f98b207e14d23e087fd04d8c170', 'c155_worker.py': 'b5bc57df2e1f9a6c5055d34b60773abd922ef39cea4d27c0c32b84cc1d7ec346'}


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
         'c155 root must be the reviewed e2e directory')
    need((c155.RUN, c155.SCOPE, c155.SECONDS, c155.MARGIN, c155.ENTRY, c155.LEASE_MINUTES)
         == ('e2e20261210c155', 'convrot_ts58_card0_c155', 2400, 2600, 'c155_worker', 480),
         'c155 constants')
    need(type(c155.comment()) is str and c155.comment().isdecimal()
         and c155.comment() != 'PENDING_COMMENT', 'c155 preregistration comment')
    base, metadata, env = prior.prepare(cases, root)
    full = c155.manifest()
    need(len(base) == 108 and len(full) == len(set(full)) == 113
         and set(full) == set(base) | set(PINS),
         'c155 manifest mismatch')
    need(len([n for n in full if n.endswith('.json')]) == 14
         and metadata == {n for n in base if n.endswith('.json')},
         'c155 JSON metadata mismatch')
    sources = dict(base)
    for name, pin in PINS.items():
        need(isinstance(pin, str) and len(pin) == 64 and set(pin) != {'P'},
             'c155 pin not final: ' + name)
        raw = source._read(source_path(root, name), 131072)
        need(source.sha(raw) == pin, 'modified c155 source: ' + name)
        sources[name] = pin
    need(set(sources) == set(full) and len(sources) == 113, 'c155 source closure mismatch')
    return {n: sources[n] for n in full}, metadata | {'c155-admission.json'}, env
