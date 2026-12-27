"""C153 registration constants: four-step lean candidate without the redundant scaled-Q check.

SCALE = 1/sqrt(128) = 0.08838834764831843, so for finite q the scaled query satisfies
|s| = |q| * SCALE <= 65504 * 0.0884 = 5790 < 65504 and the scaled-Q finiteness check cannot
fail; C152 measured it at 0.156 s per block.  The candidate removes exactly that one line
from the pinned c135_worker.py and runs the same four-step lean forward as C141, so every
walk output, step transition and refined site is compared with the pinned C140 reference.
Diagnostic only: no clip, no decode, no cache.
"""
if __package__:
    from . import c140_cases as base
else:
    import c140_cases as base

KEY = 'c153'
RUN = 'e2e20261210c153'
SCOPE = 'convrot_ts58_card0_c153'
PARENT = RUN
SECONDS, MARGIN = 2400, 2600
LEASE_MINUTES = 480
STEPS = 4
USE_CACHE = False
DO_DECODE = False
ENTRY = 'c153_worker'
PHASE = 'four_step_lean_without_redundant_scaled_q_check'
DISPOSITION = 'LEAN_FOUR_STEP_CANDIDATE_DIAGNOSTIC_ONLY'
ADMISSION = 'c153-admission.json'
COMMENT = '8117477060'
NEW_FILES = ('c141_lean_runtime.py', 'c153_guard.py', 'c153_cases.py',
             'c153_worker.py', 'c153-admission.json')


def manifest():
    names = tuple(dict.fromkeys(tuple(base.manifest()) + NEW_FILES))
    if len(names) != 113 or len(set(names)) != 113:
        raise ValueError('C153 manifest changed')
    return names


def parent():
    return PARENT


def comment():
    return COMMENT
