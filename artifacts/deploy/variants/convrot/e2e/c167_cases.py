"""C167 registration constants: four-step lean A/B with the v3 fused activation TIK kernel mounted as a projection-path runtime substitution.

Same four-step lean path as C165 (C163/C165 configuration: fa_next v4
attention, C118 process-private immutable bytes cache, no per-transfer host
copy, no per-block isfinite guard, per-step host bit-pattern truth check,
tolerance-based equivalence, STEPS=4, USE_CACHE=True, DO_DECODE=False),
with one change: the accepted v3 fused activation/quantisation TIK kernel
(built inside the run, registered through lib.fa910a_register, sealed and
digest-verified against the probe object) replaces the
``activation_lane._activation_math`` plus
``q.view(M, K//32, 32).transpose(0, 1).contiguous()`` pack inside
``block_projections.ResidentProjection.__call__``.  The C165 once timers are
kept so projection terms remain separately visible.  Every change is
worker-local; no pinned source, kernel object, weight or configuration is
modified.
"""
if __package__:
    from . import c140_cases as base
else:
    import c140_cases as base

KEY = 'c167'
RUN = 'e2e20261210c167'
SCOPE = 'convrot_ts58_card0_c167'
PARENT = RUN
SECONDS, MARGIN = 2400, 2600
LEASE_MINUTES = 480
STEPS = 4
USE_CACHE = True
DO_DECODE = False
ENTRY = 'c167_worker'
PHASE = 'four_step_lean_fused_activation_tik'
DISPOSITION = 'LEAN_FOUR_STEP_FUSED_ACTIVATION_TIK'
ADMISSION = 'c167-admission.json'
COMMENT = '8218047179'
NEW_FILES = ('c141_lean_runtime.py', 'fa_next_kernel.py', 'c167_activation.py',
             'c167_guard.py', 'c167_cases.py', 'c167_worker.py', 'c167-admission.json')


def manifest():
    names = tuple(dict.fromkeys(tuple(base.manifest()) + NEW_FILES))
    if len(names) != 115 or len(set(names)) != 115:
        raise ValueError('C167 manifest changed')
    return names


def parent():
    return PARENT


def comment():
    return COMMENT
