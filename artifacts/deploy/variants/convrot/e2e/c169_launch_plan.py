"""Controller checks for C169 (fifty-step lean + native AV decode, C168 configuration, media-tolerance measurement). Never a lease or launch by itself."""
from pathlib import Path

if __package__:
    from . import c140_launch_plan as prior, c169_cases as c169
else:
    import c140_launch_plan as prior
    import c169_cases as c169

source = prior.source
PINS = {'c141_lean_runtime.py': 'd3e80a4b8d3118463146d032050d79506a06a81bc11507f1911ab5d20a79c238', 'fa_next_kernel.py': '9d98cdca61b6b2f67bf8ae3203e8f456870e3f50729bcae0315d922281eebe6c', 'fa_next_v6_kernel.py': '887e7fec0d1a0329f00c92b7bc9929cc9732ca26992998494eb499aedac87d0e', 'c167_activation.py': 'de1f8fde2fb4ae42de04f413156c13471219b30fbfd777c5b97fb24162600b2d', 'c169_media.py': '13c28b1ccbe063d57a3a629895ad85d62dda5bfa1afd7c6fd68b9c8a08e798b2', 'c169_guard.py': '200d57a99360e5e9adfa87f1a585d64936e30f400ad0865d0e66409f045eab69', 'c169_cases.py': '8e56fe20753953b8859f949617cb6f6d8c73bfd9d2c8e8f46a55a3c7b5843881', 'c169_worker.py': 'd3c96371dba61cecaf99ece63bcd125b8cef87de548a4e73f4085150fd03a406', 'c169-admission.json': 'b65d04590a9381eb1a452ccbe7e72bfd3d297de8a101b12193eadecc2ed8bb49'}


def source_path(root, name):
    root = Path(root)
    if name == 'vae_decode_r124.py':
        return root.parents[3] / 'diagnostics/round124/NPU_vae_before124.py'
    if name == 'component-identities-323.json':
        return root.parents[1] / 'fastvideo/release_metadata/component-identities-323.json'
    if name == 'fa_next_kernel.py':
        return root.parent / 'fa_next' / 'fa_next_kernel.py'
    if name == 'fa_next_v6_kernel.py':
        return root.parent / 'fa_next' / 'fa_next_v6_kernel.py'
    p = root / name
    return p if p.is_file() else root.parent / name


def prepare(cases, root):
    root = Path(root)
    need = source.need
    need(root.is_absolute() and root.resolve() == Path(source.__file__).resolve().parent,
         'c169 root must be the reviewed e2e directory')
    need((c169.RUN, c169.SCOPE, c169.SECONDS, c169.MARGIN, c169.ENTRY, c169.LEASE_MINUTES)
         == ('e2e20261210c169', 'convrot_ts58_card0_c169', 14400, 14600, 'c169_worker', 480),
         'c169 constants')
    need((c169.KEY, c169.STEPS, c169.USE_CACHE, c169.DO_DECODE)
         == ('c169', 50, True, True), 'c169 scope constants')
    need(c169.PHASE == 'fifty_step_media_tolerance_measurement'
         and c169.STATUS == 'Awaiting'
         and c169.DISPOSITION == 'AWAITING_USER_MEDIA_TOLERANCE_DECISION',
         'c169 phase/status')
    need(type(c169.comment()) is str and c169.comment().isdecimal()
         and c169.comment() != 'PENDING_COMMENT', 'c169 preregistration comment')
    need(c169.comment() == '8295947947', 'c169 registration comment changed')
    base, metadata, env = prior.prepare(cases, root)
    full = c169.manifest()
    need(len(base) == 108 and len(full) == len(set(full)) == 117
         and set(full) == set(base) | set(PINS),
         'c169 manifest mismatch')
    need(len([n for n in full if n.endswith('.json')]) == 14
         and metadata == {n for n in base if n.endswith('.json')},
         'c169 JSON metadata mismatch')
    sources = dict(base)
    for name, pin in PINS.items():
        need(isinstance(pin, str) and len(pin) == 64 and set(pin) != {'P'},
             'c169 pin not final: ' + name)
        raw = source._read(source_path(root, name), 131072)
        need(source.sha(raw) == pin, 'modified c169 source: ' + name)
        sources[name] = pin
    need(set(sources) == set(full) and len(sources) == 117, 'c169 source closure mismatch')
    return {n: sources[n] for n in full}, metadata | {'c169-admission.json'}, env
