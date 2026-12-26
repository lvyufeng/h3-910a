"""C141 registration constants: four-step lean forward smoke test on ts-58.

Fresh private root, same request/weights/seed/routes as C140, no host cache and
no decode.  The worker must reproduce C140's first four steps (including C135's
replayed prefix) and measure the lean per-step cost.  Diagnostic only.
"""
if __package__:
    from . import c140_cases as base
else:
    import c140_cases as base

KEY = 'c141'
RUN = 'e2e20261210c141'
SCOPE = 'convrot_ts58_card0_c141'
PARENT = 'e2e20261210c141'
SECONDS, MARGIN = 2400, 2600
LEASE_MINUTES = 480
STEPS = 4
USE_CACHE = False
DO_DECODE = False
ENTRY = 'c141_worker'
PHASE = 'verified_four_step_lean_forward'
DISPOSITION = 'LEAN_FOUR_STEP_DIAGNOSTIC_ONLY'
ADMISSION = 'c141-admission.json'
COMMENT = '8083946698'
NEW_FILES = ('c141_lean_runtime.py', 'c141_guard.py', 'c141_cases.py',
             'c141_worker.py', 'c141-admission.json')


def manifest():
    names = tuple(dict.fromkeys(tuple(base.manifest()) + NEW_FILES))
    if len(names) != 113 or len(set(names)) != 113:
        raise ValueError('C141 manifest changed')
    return names


def parent():
    return PARENT


def comment():
    return COMMENT
