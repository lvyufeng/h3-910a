"""C148 registration constants: single-layer tile and projection-scaling probe.

C147 measured one RTX 4090 card at 2.823 s per DiT step (56.5 ms per block) while the
910A single-card path needs 135.95 s per step (2.69 s per block, 52 INT8 launches per
block).  This probe measures, on ts-58 physical card 0 with the real store weights and
the genuine first-request rows, (A) one whole block at the admitted tile sizes 1024 and
512 and (B) the raw ConvRot INT8 projections at several rows-per-launch values, so the
per-launch fixed cost can be separated from kernel work.  Diagnostic only: no DiT step
series, no terminal rows, no clip and no change to any pinned source.
"""
if __package__:
    from . import c140_cases as base
else:
    import c140_cases as base

KEY = 'c148'
RUN = 'e2e20261210c148'
SCOPE = 'convrot_ts58_card0_c148'
PARENT = RUN
SECONDS, MARGIN = 2400, 2500
LEASE_MINUTES = 480
STEPS = 0
USE_CACHE = False
DO_DECODE = False
ENTRY = 'c148_tile_worker'
PHASE = 'layer_tile_and_projection_scaling_probe'
DISPOSITION = 'DIAGNOSTIC_PROBE_NO_CLIP_NO_GENERATION'
ADMISSION = 'c148-admission.json'
COMMENT = '8113358424'
NEW_FILES = ('c141_lean_runtime.py', 'c148_guard.py', 'c148_cases.py',
             'c148_tile_worker.py', 'c148-admission.json')


def manifest():
    names = tuple(dict.fromkeys(tuple(base.manifest()) + NEW_FILES))
    if len(names) != 113 or len(set(names)) != 113:
        raise ValueError('C148 manifest changed')
    return names


def parent():
    return PARENT


def comment():
    return COMMENT
