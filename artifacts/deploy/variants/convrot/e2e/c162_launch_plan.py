"""Controller checks for C162 (four-step lean cache with the fa_next attention kernel). Never a lease or launch by itself."""
from pathlib import Path

if __package__:
    from . import c140_launch_plan as prior, c162_cases as c162
else:
    import c140_launch_plan as prior
    import c162_cases as c162

source = prior.source
PINS = {'c141_lean_runtime.py': 'd3e80a4b8d3118463146d032050d79506a06a81bc11507f1911ab5d20a79c238', 'c162_guard.py': '80289f2fa9ab3182fbd2b1bec713acee25ad55ab3b446ddb561f68ef6e2ceab8', 'c162_cases.py': 'eec5530777fac1fa42d17fb200ffee8b5c941cd504db1e8eb84c2c85b134674f', 'c162-admission.json': 'b0d417cfa540a07cb9ad80f82dcb7424c3c449c8dc3a006734ec19dc7b2c89f6', 'c162_worker.py': '16f0fd423d4e43294c67de63575d1c607cd36b9ee230b77c4fb76001f5791a34', 'fa_next_kernel.py': '9d98cdca61b6b2f67bf8ae3203e8f456870e3f50729bcae0315d922281eebe6c'}


def source_path(root, name):
    root = Path(root)
    if name == 'vae_decode_r124.py':
        return root.parents[3] / 'diagnostics/round124/NPU_vae_before124.py'
    if name == 'component-identities-323.json':
        return root.parents[1] / 'fastvideo/release_metadata/component-identities-323.json'
    if name == 'fa_next_kernel.py':
        return root.parent / 'fa_next' / 'fa_next_kernel.py'
    p = root / name
    return p if p.is_file() else root.parent / name


def prepare(cases, root):
    root = Path(root)
    need = source.need
    need(root.is_absolute() and root.resolve() == Path(source.__file__).resolve().parent,
         'c162 root must be the reviewed e2e directory')
    need((c162.RUN, c162.SCOPE, c162.SECONDS, c162.MARGIN, c162.ENTRY, c162.LEASE_MINUTES)
         == ('e2e20261210c162', 'convrot_ts58_card0_c162', 2400, 2600, 'c162_worker', 480),
         'c162 constants')
    need(type(c162.comment()) is str and c162.comment().isdecimal()
         and c162.comment() != 'PENDING_COMMENT', 'c162 preregistration comment')
    base, metadata, env = prior.prepare(cases, root)
    full = c162.manifest()
    need(len(base) == 108 and len(full) == len(set(full)) == 114
         and set(full) == set(base) | set(PINS),
         'c162 manifest mismatch')
    need(len([n for n in full if n.endswith('.json')]) == 14
         and metadata == {n for n in base if n.endswith('.json')},
         'c162 JSON metadata mismatch')
    sources = dict(base)
    for name, pin in PINS.items():
        need(isinstance(pin, str) and len(pin) == 64 and set(pin) != {'P'},
             'c162 pin not final: ' + name)
        raw = source._read(source_path(root, name), 131072)
        need(source.sha(raw) == pin, 'modified c162 source: ' + name)
        sources[name] = pin
    need(set(sources) == set(full) and len(sources) == 114, 'c162 source closure mismatch')
    return {n: sources[n] for n in full}, metadata | {'c162-admission.json'}, env
