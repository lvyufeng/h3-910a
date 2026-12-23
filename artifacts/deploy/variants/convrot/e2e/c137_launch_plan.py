"""Controller checks for C137 (long-lease single-card full generation retry).

Never a lease or launch by itself.  Verifies the frozen C135 closure, then the
six C137 additions (guard, cases, worker, the unchanged decode_av.py and R124
VAE wrapper, and this admission) against pins.  Returns the full 104-file
manifest hash map, 13 JSON metadata names and the inherited environment.
"""
from pathlib import Path

if __package__:
    from . import c135_launch_plan as prior, c137_cases as c137
else:
    import c135_launch_plan as prior
    import c137_cases as c137

source = prior.source
PINS = {
    'c137_guard.py': 'c3a09e0373d39c28443b5d96b086ca1cdb834b498b55ed07ba73bac2dbd7fda6',
    'c137_cases.py': '9d2b2f890df7e6931b7b2655fb145d4dc0cfc6ddf4835804f84922c07b95a0c0',
    'c137_worker.py': 'a4e02c299e9b2058403f34ada2de80e2b6c2d069088bf29dd64dd8200aa9714d',
    'decode_av.py': '347ff6062bbb848d9244fe8f257c76b622b4a3bf9b3aa6008d48b27b69612053',
    'vae_decode_r124.py': '4d5bbe4ff0f4b5d00757682b76465a16356aff5cc28b40f3caeb53e858731827',
    'c137-admission.json': '275fadc37f52871abf2025ab4158f46a2dddc054cfa148e175ed24d9db2d73fd',
}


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
         'C137 root must be the reviewed e2e directory')
    need((c137.RUN, c137.SCOPE, c137.SECONDS, c137.MARGIN, c137.ENTRY, c137.LEASE_MINUTES)
         == ('e2e20261210c137', 'convrot_ts58_card0_c137', 23400, 23550, 'c137_worker', 480),
         'C137 constants')
    need(type(c137.comment()) is str and c137.comment().isdecimal()
         and c137.comment() != 'PENDING_COMMENT', 'C137 preregistration comment')
    base, metadata, env = prior.prepare(cases, root)
    inherited = cases.files('c124')
    full = c137.manifest()
    need(len(base) == 98 and len(inherited) == 93
         and len(full) == len(set(full)) == 104
         and set(full) == set(base) | set(PINS), 'C137 manifest mismatch')
    need(len([n for n in full if n.endswith('.json')]) == 13
         and metadata == {n for n in base if n.endswith('.json')}, 'C137 JSON metadata mismatch')
    sources = dict(base)
    for name, pin in PINS.items():
        need(isinstance(pin, str) and len(pin) == 64 and set(pin) != {'P'},
             'C137 pin not final: ' + name)
        raw = source._read(source_path(root, name), 131072)
        need(source.sha(raw) == pin, 'modified C137 source: ' + name)
        sources[name] = pin
    need(set(sources) == set(full) and len(sources) == 104, 'C137 source closure mismatch')
    return {n: sources[n] for n in full}, metadata | {'c137-admission.json'}, env
