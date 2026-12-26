"""C142 registration constants: fifty-step lean + host pack cache + native AV decode.

Fresh private root on ts-58, same request/weights/seed/routes as C140.  Adds the
C118-style process-private immutable host packed-weight cache (layers 10..49) to
the lean C141 path and publishes one native-AV diagnostic MP4.  Must reproduce
C140's 50 step transitions, terminal rows and clip exactly.  Diagnostic only.
"""
if __package__:
    from . import c140_cases as base
else:
    import c140_cases as base

KEY = 'c142'
RUN = 'e2e20261210c142'
SCOPE = 'convrot_ts58_card0_c142'
PARENT = 'e2e20261210c141'
SECONDS, MARGIN = 14400, 14600
LEASE_MINUTES = 480
STEPS = 50
USE_CACHE = True
DO_DECODE = True
ENTRY = 'c142_worker'
PHASE = 'fifty_step_lean_cache_native_av_decode_verified'
DISPOSITION = 'SINGLE_CARD_DIAGNOSTIC_CLIP_ONLY_LEAN_CACHE'
ADMISSION = 'c142-admission.json'
COMMENT = '8083949620'
NEW_FILES = ('c141_lean_runtime.py', 'c142_guard.py', 'c142_cases.py',
             'c142_worker.py', 'c142-admission.json')


def manifest():
    names = tuple(dict.fromkeys(tuple(base.manifest()) + NEW_FILES))
    if len(names) != 113 or len(set(names)) != 113:
        raise ValueError('C142 manifest changed')
    return names


def parent():
    return PARENT


def comment():
    return COMMENT
