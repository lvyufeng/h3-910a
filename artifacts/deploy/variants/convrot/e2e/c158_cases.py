"""C158 registration constants: four-step lean with the C118 cache, both verified candidates and the float-status monitor.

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

KEY = 'c158'
RUN = 'e2e20261210c158'
SCOPE = 'convrot_ts58_card0_c158'
PARENT = RUN
SECONDS, MARGIN = 2400, 2600
LEASE_MINUTES = 480
STEPS = 4
USE_CACHE = True
DO_DECODE = False
ENTRY = 'c158_worker'
PHASE = 'four_step_lean_cache_float_status_monitor_observation'
DISPOSITION = 'LEAN_FOUR_STEP_CANDIDATE_OBSERVATION_ONLY'
ADMISSION = 'c158-admission.json'
COMMENT = '8143443203'
NEW_FILES = ('c141_lean_runtime.py', 'c158_guard.py', 'c158_cases.py',
             'c158_worker.py', 'c158-admission.json')


def manifest():
    names = tuple(dict.fromkeys(tuple(base.manifest()) + NEW_FILES))
    if len(names) != 113 or len(set(names)) != 113:
        raise ValueError('C158 manifest changed')
    return names


def parent():
    return PARENT


def comment():
    return COMMENT
