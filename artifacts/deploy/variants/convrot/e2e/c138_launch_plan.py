"""Controller checks for C138 (long-lease single-card full generation retry).

Never a lease or launch by itself.  Verifies the frozen C135 closure, then the
six C138 additions (guard, cases, worker, the unchanged decode_av.py and R124
VAE wrapper, and this admission) against pins.  Returns the full 104-file
manifest hash map, 13 JSON metadata names and the inherited environment.
"""
from pathlib import Path

if __package__:
    from . import c135_launch_plan as prior, c138_cases as c138
else:
    import c135_launch_plan as prior
    import c138_cases as c138

source = prior.source
PINS = {
    'c138_guard.py': 'b00d2e5fa6363fc3893ca275654533201e17b187ff036fc5fdaa881907bebd09',
    'c138_cases.py': 'deb6002111a2b9bb968547a8112c8c7436c7f97e0c1d255cfd97d8cd1195f866',
    'c138_worker.py': 'e32c1e2c6977f336714895bcf38fcbca04150197fce17591216c1765a925ec33',
    'decode_av.py': '347ff6062bbb848d9244fe8f257c76b622b4a3bf9b3aa6008d48b27b69612053',
    'vae_decode_r124.py': '4d5bbe4ff0f4b5d00757682b76465a16356aff5cc28b40f3caeb53e858731827',
    'c138-admission.json': 'a3062baec12991d25491553d4b82f21da1c8e306ecec47e47eb51b66e648712a',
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
         'C138 root must be the reviewed e2e directory')
    need((c138.RUN, c138.SCOPE, c138.SECONDS, c138.MARGIN, c138.ENTRY, c138.LEASE_MINUTES)
         == ('e2e20261210c138', 'convrot_ts58_card0_c138', 23400, 23550, 'c138_worker', 480),
         'C138 constants')
    need(type(c138.comment()) is str and c138.comment().isdecimal()
         and c138.comment() != 'PENDING_COMMENT', 'C138 preregistration comment')
    base, metadata, env = prior.prepare(cases, root)
    inherited = cases.files('c124')
    full = c138.manifest()
    need(len(base) == 98 and len(inherited) == 93
         and len(full) == len(set(full)) == 104
         and set(full) == set(base) | set(PINS), 'C138 manifest mismatch')
    need(len([n for n in full if n.endswith('.json')]) == 13
         and metadata == {n for n in base if n.endswith('.json')}, 'C138 JSON metadata mismatch')
    sources = dict(base)
    for name, pin in PINS.items():
        need(isinstance(pin, str) and len(pin) == 64 and set(pin) != {'P'},
             'C138 pin not final: ' + name)
        raw = source._read(source_path(root, name), 131072)
        need(source.sha(raw) == pin, 'modified C138 source: ' + name)
        sources[name] = pin
    need(set(sources) == set(full) and len(sources) == 104, 'C138 source closure mismatch')
    return {n: sources[n] for n in full}, metadata | {'c138-admission.json'}, env
