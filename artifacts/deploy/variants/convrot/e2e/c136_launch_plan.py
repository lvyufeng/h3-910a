"""Controller checks for C136 (long-lease single-card full generation).

Never a lease or launch by itself.  Verifies the frozen C135 closure, then the
six C136 additions (guard, cases, worker, the unchanged decode_av.py and R124
VAE wrapper, and this admission) against pins.  Returns the full 104-file
manifest hash map, 13 JSON metadata names and the inherited environment.
"""
from pathlib import Path

if __package__:
    from . import c135_launch_plan as prior, c136_cases as c136
else:
    import c135_launch_plan as prior
    import c136_cases as c136

source = prior.source
PINS = {
    'c136_guard.py': 'a9355ad43d47dd7d873e6ec92edd93352d0cfee6f727e271cc747e3c48bb5c30',
    'c136_cases.py': 'ac72fc027c3d6c0afd6fcbd42a0b84394dc9691906d7939497d490b757b35edf',
    'c136_worker.py': '308cfca261eb0e89ec236285aa4d90f0fd020052d32c6f5097d4677e77d2d994',
    'decode_av.py': '347ff6062bbb848d9244fe8f257c76b622b4a3bf9b3aa6008d48b27b69612053',
    'vae_decode_r124.py': '4d5bbe4ff0f4b5d00757682b76465a16356aff5cc28b40f3caeb53e858731827',
    'c136-admission.json': 'a99bf62c8d94d3002257a2a2947e074ce4a46f8923b91aad67cba9e3a0649dde',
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
         'C136 root must be the reviewed e2e directory')
    need((c136.RUN, c136.SCOPE, c136.SECONDS, c136.MARGIN, c136.ENTRY, c136.LEASE_MINUTES)
         == ('e2e20261210c136', 'convrot_ts58_card0_c136', 23400, 23550, 'c136_worker', 480),
         'C136 constants')
    need(type(c136.comment()) is str and c136.comment().isdecimal()
         and c136.comment() != 'PENDING_COMMENT', 'C136 preregistration comment')
    base, metadata, env = prior.prepare(cases, root)
    inherited = cases.files('c124')
    full = c136.manifest()
    need(len(base) == 98 and len(inherited) == 93
         and len(full) == len(set(full)) == 104
         and set(full) == set(base) | set(PINS), 'C136 manifest mismatch')
    need(len([n for n in full if n.endswith('.json')]) == 13
         and metadata == {n for n in base if n.endswith('.json')}, 'C136 JSON metadata mismatch')
    sources = dict(base)
    for name, pin in PINS.items():
        need(isinstance(pin, str) and len(pin) == 64 and set(pin) != {'P'},
             'C136 pin not final: ' + name)
        raw = source._read(source_path(root, name), 131072)
        need(source.sha(raw) == pin, 'modified C136 source: ' + name)
        sources[name] = pin
    need(set(sources) == set(full) and len(sources) == 104, 'C136 source closure mismatch')
    return {n: sources[n] for n in full}, metadata | {'c136-admission.json'}, env
