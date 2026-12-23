"""Controller checks for C139 (long-lease single-card full generation retry).

Never a lease or launch by itself.  Verifies the frozen C135 closure, then the
six C139 additions (guard, cases, worker, decode_av_c139.py — decode_av.py with only
two wrapper .eval() calls added — the R124 VAE wrapper, and this admission) against pins.  Returns the full 104-file
manifest hash map, 13 JSON metadata names and the inherited environment.
"""
from pathlib import Path

if __package__:
    from . import c135_launch_plan as prior, c139_cases as c139
else:
    import c135_launch_plan as prior
    import c139_cases as c139

source = prior.source
PINS = {
    'c139_guard.py': '10680d1223051c91787784ff1f639c915f6532b1f6dd855c9d06b1080458eefb',
    'c139_cases.py': 'e2b65af721d2f8bd6cd1d1eb2252b27b6736ff114aca3952bbe77d7e4db239b7',
    'c139_worker.py': '416d80ef3a755f0f452f05637f85547bdffebbf929d6f8145584ae799bc485ac',
    'decode_av_c139.py': 'e7b1286073a0d5888e24afabf7a55b4caabfe7da74ae622a5eb5139c47652010',
    'vae_decode_r124.py': '4d5bbe4ff0f4b5d00757682b76465a16356aff5cc28b40f3caeb53e858731827',
    'c139-admission.json': '3dcb49325fa1ddd1a071e5d6861a47a50310164defc65af1923f9ed8090cf172',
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
         'C139 root must be the reviewed e2e directory')
    need((c139.RUN, c139.SCOPE, c139.SECONDS, c139.MARGIN, c139.ENTRY, c139.LEASE_MINUTES)
         == ('e2e20261210c139', 'convrot_ts58_card0_c139', 23400, 23550, 'c139_worker', 480),
         'C139 constants')
    need(type(c139.comment()) is str and c139.comment().isdecimal()
         and c139.comment() != 'PENDING_COMMENT', 'C139 preregistration comment')
    base, metadata, env = prior.prepare(cases, root)
    inherited = cases.files('c124')
    full = c139.manifest()
    need(len(base) == 98 and len(inherited) == 93
         and len(full) == len(set(full)) == 104
         and set(full) == set(base) | set(PINS), 'C139 manifest mismatch')
    need(len([n for n in full if n.endswith('.json')]) == 13
         and metadata == {n for n in base if n.endswith('.json')}, 'C139 JSON metadata mismatch')
    sources = dict(base)
    for name, pin in PINS.items():
        need(isinstance(pin, str) and len(pin) == 64 and set(pin) != {'P'},
             'C139 pin not final: ' + name)
        raw = source._read(source_path(root, name), 131072)
        need(source.sha(raw) == pin, 'modified C139 source: ' + name)
        sources[name] = pin
    need(set(sources) == set(full) and len(sources) == 104, 'C139 source closure mismatch')
    return {n: sources[n] for n in full}, metadata | {'c139-admission.json'}, env
