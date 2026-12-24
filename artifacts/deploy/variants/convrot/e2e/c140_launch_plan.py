"""Controller checks for C140 (long-lease single-card full generation retry).

Never a lease or launch by itself.  Verifies the frozen C135 closure, then the
ten C140 additions (guard, cases, worker, decode_av_c140.py — decode_av.py plus
two wrapper .eval() calls and the audited C111/C115 exact-FP32 audio
convolution routing — the routing helper, C111/C106 and original decode_av.py,
the R124 VAE wrapper, and this admission) against pins.  Returns the full
108-file manifest hash map, 13 JSON metadata names and the inherited environment.
"""
from pathlib import Path

if __package__:
    from . import c135_launch_plan as prior, c140_cases as c140
else:
    import c135_launch_plan as prior
    import c140_cases as c140

source = prior.source
PINS = {
    'c140_guard.py': 'a0c36311b1374396261ec707ecadcefdf6c61b0e27b1cae6d7c8fcd5ff87ac7e',
    'c140_cases.py': 'b085fb4b9ba68183b1c9b5c033a382b78584f1c38b3fcc9d49dbb7db1ef10034',
    'c140_worker.py': '80400acefe0b2e6bfca1ca98d4ae820c5f8be40ccc894d02795e7fdeeaac0a12',
    'decode_av_c140.py': '62c4740acb60e7cbb78bdef577f138311a686377129472a4852dfa2f4e3cf49b',
    'audio_fp32_route_c140.py': 'edf632e37f4d7708b9b26c1d3a6e00e789c3c768916b108ffd1dd56ae814dfbd',
    'c111_audio_wide.py': '8a4e12215b3c770d3b8c8b83c195502de1bf3743af30411bdc8c3aa22f6c94ff',
    'c106_audio_decoder.py': 'f3a7e946b8c03b05d021fe6eee93d1a77785f1e55819ba3def59baabade4fbec',
    'decode_av.py': '347ff6062bbb848d9244fe8f257c76b622b4a3bf9b3aa6008d48b27b69612053',
    'vae_decode_r124.py': '4d5bbe4ff0f4b5d00757682b76465a16356aff5cc28b40f3caeb53e858731827',
    'c140-admission.json': 'cf34d957c62187cd102b7e60d6a9cd48401548fa3b5d11b0905e27be67374fd9',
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
         'C140 root must be the reviewed e2e directory')
    need((c140.RUN, c140.SCOPE, c140.SECONDS, c140.MARGIN, c140.ENTRY, c140.LEASE_MINUTES)
         == ('e2e20261210c140', 'convrot_ts58_card0_c140', 23400, 23550, 'c140_worker', 480),
         'C140 constants')
    need(type(c140.comment()) is str and c140.comment().isdecimal()
         and c140.comment() != 'PENDING_COMMENT', 'C140 preregistration comment')
    base, metadata, env = prior.prepare(cases, root)
    inherited = cases.files('c124')
    full = c140.manifest()
    need(len(base) == 98 and len(inherited) == 93
         and len(full) == len(set(full)) == 108
         and set(full) == set(base) | set(PINS), 'C140 manifest mismatch')
    need(len([n for n in full if n.endswith('.json')]) == 13
         and metadata == {n for n in base if n.endswith('.json')}, 'C140 JSON metadata mismatch')
    sources = dict(base)
    for name, pin in PINS.items():
        need(isinstance(pin, str) and len(pin) == 64 and set(pin) != {'P'},
             'C140 pin not final: ' + name)
        raw = source._read(source_path(root, name), 131072)
        need(source.sha(raw) == pin, 'modified C140 source: ' + name)
        sources[name] = pin
    need(set(sources) == set(full) and len(sources) == 108, 'C140 source closure mismatch')
    return {n: sources[n] for n in full}, metadata | {'c140-admission.json'}, env
