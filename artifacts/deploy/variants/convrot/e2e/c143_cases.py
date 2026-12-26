"""C143 registration constants: repeat of C142 fifty-step lean + host cache + native AV decode.

Fresh private root on ts-58, same request/weights/seed/routes/decode as C140
and C142.  Re-runs the C142 path unchanged to determine whether the observed
video decode difference is reproducible.  Must reproduce C140's 50 step
transitions, terminal rows and clip exactly for completed=true.  Diagnostic only.
"""
if __package__:
    from . import c140_cases as base
else:
    import c140_cases as base

KEY = 'c143'
RUN = 'e2e20261210c143'
SCOPE = 'convrot_ts58_card0_c143'
PARENT = 'e2e20261210c141'
SECONDS, MARGIN = 14400, 14600
LEASE_MINUTES = 480
STEPS = 50
USE_CACHE = True
DO_DECODE = True
ENTRY = 'c143_worker'
PHASE = 'fifty_step_lean_cache_native_av_decode_reproduced'
DISPOSITION = 'SINGLE_CARD_DIAGNOSTIC_CLIP_ONLY_LEAN_CACHE_REPRO'
ADMISSION = 'c143-admission.json'
COMMENT = '8087007134'
NEW_FILES = ('c141_lean_runtime.py', 'c143_guard.py', 'c143_cases.py',
             'c143_worker.py', 'c143-admission.json')


def manifest():
    names = tuple(dict.fromkeys(tuple(base.manifest()) + NEW_FILES))
    if len(names) != 113 or len(set(names)) != 113:
        raise ValueError('C143 manifest changed')
    return names


def parent():
    return PARENT


def comment():
    return COMMENT
