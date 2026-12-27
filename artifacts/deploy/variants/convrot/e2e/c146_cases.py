"""C146 registration constants: native video VAE decode determinism probe (second correction).

C144 stopped after 24 s on a probe defect (it required decode_av._runtime to return a
non-None ACL precision observation, which this build does not provide) and C145 stopped
immediately on a second probe defect (the worker passed a hard-coded case key to the guard,
so the guard refused the fresh root).  Neither attempt loaded the VAE or decoded anything.
C146 repeats the same probe with both defects corrected, on a fresh private root and the
same 480-minute ts-58 dormant lease.  Diagnostic only.
"""
if __package__:
    from . import c140_cases as base
else:
    import c140_cases as base

KEY = 'c146'
RUN = 'e2e20261210c146'
SCOPE = 'convrot_ts58_card0_c146'
PARENT = 'e2e20261210c144'
SECONDS, MARGIN = 2400, 2500
LEASE_MINUTES = 480
STEPS = 0
USE_CACHE = False
DO_DECODE = False
ENTRY = 'c146_probe_worker'
PHASE = 'video_vae_decode_determinism_probe'
DISPOSITION = 'DIAGNOSTIC_PROBE_NO_CLIP_NO_GENERATION'
ADMISSION = 'c146-admission.json'
COMMENT = '8110018657'
NEW_FILES = ('c141_lean_runtime.py', 'c146_guard.py', 'c146_cases.py',
             'c146_probe_worker.py', 'c146-admission.json')


def manifest():
    names = tuple(dict.fromkeys(tuple(base.manifest()) + NEW_FILES))
    if len(names) != 113 or len(set(names)) != 113:
        raise ValueError('C146 manifest changed')
    return names


def parent():
    return PARENT


def comment():
    return COMMENT
