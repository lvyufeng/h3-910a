"""C161: real Q/K/V capture for the fa_next kernel probe (diagnostic only).

Stages the C150 private source tree byte-for-byte, then adds only this probe's
own files.  No pinned file is edited.  The worker runs one real block through
the admitted C150 path and saves the exact Q/K/V handed to attention.
"""
if __package__:
    from . import c150_cases as base
else:
    import c150_cases as base

KEY = 'c161'
RUN = 'e2e20261210c161'
SCOPE = 'convrot_ts58_card0_c161'
PARENT = 'e2e20261210c150'
SECONDS, MARGIN = 3000, 3100
LEASE_MINUTES = 480
STEPS = 0
USE_CACHE = False
DO_DECODE = False
ENTRY = 'c161_capture'
PHASE = 'qkv_capture_for_fa_next'
DISPOSITION = 'DIAGNOSTIC_PROBE_NO_CLIP_NO_GENERATION'
ADMISSION = 'c161-admission.json'
COMMENT = '0'
NEW_FILES = tuple(base.NEW_FILES) + (
    'c161_guard.py', 'c161_cases.py', 'c161_capture.py', ADMISSION)


def manifest():
    names = tuple(dict.fromkeys(tuple(base.manifest()) + NEW_FILES))
    if len(names) != 108 + len(NEW_FILES) or len(set(names)) != len(names):
        raise ValueError('C161 manifest changed')
    return names


def parent():
    return PARENT


def comment():
    return COMMENT
