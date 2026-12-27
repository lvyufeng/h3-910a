"""C145 registration constants: native video VAE decode determinism probe (corrected).

C144 stopped after 24 s on a defect in the probe itself (it required
decode_av._runtime to return a non-None ACL precision observation, which this
build does not provide and which C140/C142/C143 also record as None); no decode
ran.  C145 repeats the same probe with that check corrected, on a fresh private
root and the same 480-minute ts-58 dormant lease.  Diagnostic only.
"""
if __package__:
    from . import c140_cases as base
else:
    import c140_cases as base

KEY = 'c145'
RUN = 'e2e20261210c145'
SCOPE = 'convrot_ts58_card0_c145'
PARENT = 'e2e20261210c144'
SECONDS, MARGIN = 2400, 2500
LEASE_MINUTES = 480
STEPS = 0
USE_CACHE = False
DO_DECODE = False
ENTRY = 'c145_probe_worker'
PHASE = 'video_vae_decode_determinism_probe'
DISPOSITION = 'DIAGNOSTIC_PROBE_NO_CLIP_NO_GENERATION'
ADMISSION = 'c145-admission.json'
COMMENT = '8109937572'
NEW_FILES = ('c141_lean_runtime.py', 'c145_guard.py', 'c145_cases.py',
             'c145_probe_worker.py', 'c145-admission.json')


def manifest():
    names = tuple(dict.fromkeys(tuple(base.manifest()) + NEW_FILES))
    if len(names) != 113 or len(set(names)) != 113:
        raise ValueError('C145 manifest changed')
    return names


def parent():
    return PARENT


def comment():
    return COMMENT
