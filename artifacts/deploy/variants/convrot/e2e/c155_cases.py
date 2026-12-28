"""C155 registration constants: four-step lean with the C118 cache and both verified candidates.

Two candidates were verified on device and change no numeric result: C153 (drop the
provably redundant scaled-Q finiteness check, -6.2 s per warm step) and C154 (hand the
packed payload to `_put` without the per-transfer host copy, -8.354 s per step).  This case
runs the same four-step lean forward as C141/C142 with the host pack cache enabled, with
both candidates applied as runtime substitutions inside this worker only, so no inherited
source, kernel, weight or configuration is modified.  Every walk output, step transition,
final live row and refined site is compared with the pinned C140 reference.
"""
if __package__:
    from . import c140_cases as base
else:
    import c140_cases as base

KEY = 'c155'
RUN = 'e2e20261210c155'
SCOPE = 'convrot_ts58_card0_c155'
PARENT = RUN
SECONDS, MARGIN = 2400, 2600
LEASE_MINUTES = 480
STEPS = 4
USE_CACHE = True
DO_DECODE = False
ENTRY = 'c155_worker'
PHASE = 'four_step_lean_cache_with_both_verified_candidates'
DISPOSITION = 'LEAN_FOUR_STEP_CANDIDATE_DIAGNOSTIC_ONLY'
ADMISSION = 'c155-admission.json'
COMMENT = '8134898656'
NEW_FILES = ('c141_lean_runtime.py', 'c155_guard.py', 'c155_cases.py',
             'c155_worker.py', 'c155-admission.json')


def manifest():
    names = tuple(dict.fromkeys(tuple(base.manifest()) + NEW_FILES))
    if len(names) != 113 or len(set(names)) != 113:
        raise ValueError('C155 manifest changed')
    return names


def parent():
    return PARENT


def comment():
    return COMMENT
