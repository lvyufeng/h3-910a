"""C159 registration constants: two-step lean that localises which operator raises the float-status flag.

C159 localises the flag source that C158 observed.

C155 already runs C153 (drop the provably redundant scaled-Q finiteness check, -6.2 s per
warm step) and C154 (hand the packed payload to `_put` without the per-transfer host copy,
-8.354 s per step).  C158 adds the approved overflow plan: the per-block q/k/v
`isfinite().all()` guard (0.472 s per block) is replaced by the 910A float-status register
(0.286 ms per block, C156/C157) plus one host-side bit-pattern truth check per step
(C157b proved the device-side boolean reductions are unreliable on this card).

This is an observation run: the status flags are recorded per block and the host bit check
fails only on real non-finite values, so a healthy run reports whether any legitimate
operator raises an overflow flag.  All substitutions live inside this worker only; no
inherited source, kernel, weight or configuration is modified, and every C140 equivalence
and cache receipt assertion still applies.
"""
if __package__:
    from . import c140_cases as base
else:
    import c140_cases as base

KEY = 'c159'
RUN = 'e2e20261210c159'
SCOPE = 'convrot_ts58_card0_c159'
PARENT = RUN
SECONDS, MARGIN = 2400, 2600
LEASE_MINUTES = 480
STEPS = 2
USE_CACHE = True
DO_DECODE = False
ENTRY = 'c159_worker'
PHASE = 'two_step_lean_float_status_window_localisation'
DISPOSITION = 'LEAN_TWO_STEP_FLAG_SOURCE_LOCALISATION_ONLY'
ADMISSION = 'c159-admission.json'
COMMENT = '8144551288'
NEW_FILES = ('c141_lean_runtime.py', 'c159_guard.py', 'c159_cases.py',
             'c159_worker.py', 'c159-admission.json')


def manifest():
    names = tuple(dict.fromkeys(tuple(base.manifest()) + NEW_FILES))
    if len(names) != 113 or len(set(names)) != 113:
        raise ValueError('C159 manifest changed')
    return names


def parent():
    return PARENT


def comment():
    return COMMENT
