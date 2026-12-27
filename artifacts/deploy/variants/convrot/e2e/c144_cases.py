"""C144 registration constants: native video VAE decode determinism probe.

Fresh private root on ts-58 physical card 0, same admitted decode sources as
C140/C142/C143 (decode_av_c140.py, vae_decode_r124.py, component identities and
the audited FA pair).  No DiT step, no terminal rows and no clip is produced:
the probe decodes one fixed synthetic latent repeatedly to test whether the
video VAE decode stage is bitwise reproducible for identical input.
Diagnostic only.
"""
if __package__:
    from . import c140_cases as base
else:
    import c140_cases as base

KEY = 'c144'
RUN = 'e2e20261210c144'
SCOPE = 'convrot_ts58_card0_c144'
PARENT = RUN
SECONDS, MARGIN = 2400, 2500
LEASE_MINUTES = 480
STEPS = 0
USE_CACHE = False
DO_DECODE = False
ENTRY = 'c144_probe_worker'
PHASE = 'video_vae_decode_determinism_probe'
DISPOSITION = 'DIAGNOSTIC_PROBE_NO_CLIP_NO_GENERATION'
ADMISSION = 'c144-admission.json'
COMMENT = '8109883363'
NEW_FILES = ('c141_lean_runtime.py', 'c144_guard.py', 'c144_cases.py',
             'c144_probe_worker.py', 'c144-admission.json')


def manifest():
    names = tuple(dict.fromkeys(tuple(base.manifest()) + NEW_FILES))
    if len(names) != 113 or len(set(names)) != 113:
        raise ValueError('C144 manifest changed')
    return names


def parent():
    return PARENT


def comment():
    return COMMENT
