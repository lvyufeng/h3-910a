"""C169 registration constants: C168 fifty-step lean + decode with the strict C140
media equality gate replaced by a media-tolerance MEASUREMENT.

Same C168 configuration (`STEPS=50`, `USE_CACHE=True`, `DO_DECODE=True`,
`SECONDS=14400`, `MARGIN=14600`, v3 fused activation TIK kernel, `fa_next`
v6, C118 process-private immutable bytes cache, C168 explicit numeric
tolerance `TOL` unchanged).  The only change is the terminal media gate:
`c141_lean_runtime.py` line 635 (`need(r['media'] == ref['media'], ...)`) and
the C140 clip-digest assertions are overridden at runtime by `c169_worker`,
which decodes both clips and records per-frame video deltas/PSNR and audio PCM
deltas instead of treating bit differences as fatal.  Structural media
failures still abort the run.

Thresholds are a proposal for the user; until the user decides, this case
reports `Awaiting` (`DISPOSITION=AWAITING_USER_MEDIA_TOLERANCE_DECISION`), not
Keep.  No pinned or inherited file is modified.
"""
if __package__:
    from . import c140_cases as base
else:
    import c140_cases as base

KEY = 'c169'
RUN = 'e2e20261210c169'
SCOPE = 'convrot_ts58_card0_c169'
PARENT = RUN
SECONDS, MARGIN = 14400, 14600
LEASE_MINUTES = 480
STEPS = 50
USE_CACHE = True
DO_DECODE = True
ENTRY = 'c169_worker'
PHASE = 'fifty_step_media_tolerance_measurement'
DISPOSITION = 'AWAITING_USER_MEDIA_TOLERANCE_DECISION'
STATUS = 'Awaiting'
ADMISSION = 'c169-admission.json'
COMMENT = '8295947947'
C140_REFERENCE = {
    'clip_sha256': 'bca2354b5c949f766807cc25b60013a9fde4c2a8f85494d18521f68faa1f7165',
    'gate': '6754d35b7c5bc30aabd786a1511087e69f68c9c6b4a07fa74e0f044364923a6e',
    'receipt': 'd4a4c47ec90b8ab5b5c196da60894c4864321e00336f9dd5fa38b9227ffb58b6',
    'clip_bytes': 1123258,
}
NEW_FILES = ('c141_lean_runtime.py', 'fa_next_kernel.py', 'fa_next_v6_kernel.py',
             'c167_activation.py', 'c169_media.py', 'c169_guard.py', 'c169_cases.py',
             'c169_worker.py', 'c169-admission.json')


def manifest():
    names = tuple(dict.fromkeys(tuple(base.manifest()) + NEW_FILES))
    if len(names) != 117 or len(set(names)) != 117:
        raise ValueError('C169 manifest changed')
    return names


def parent():
    return PARENT


def comment():
    return COMMENT
