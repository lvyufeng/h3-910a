"""C168 registration constants: fifty-step lean + native AV decode with the C167 fused activation TIK kernel and fa_next v6.

C167 configuration scaled to the C142/C163 scope (`STEPS=50`,
`USE_CACHE=True`, `DO_DECODE=True`, `SECONDS=14400`, `MARGIN=14600`): the
C118 process-private immutable bytes cache, no per-transfer host copy (C154),
no per-block isfinite guard (C158), the float-status register plus one
host-side bit-pattern truth check per step, explicit tolerance comparisons in
place of the bit-exact C140 equality assertions, and the accepted v3 fused
activation/quantisation TIK kernel mounted inside `ResidentProjection.__call__`
as in C167.  The attention backend is `fa_next` v6 (K/V double-buffer prefetch,
key `fa_next_v6_br128_bc256`, symbol `fa_next_v6_br128_bc256__kernel0`,
blockDim 32, object sha256 `9e92a5cf...`) built inside the private run root and
mounted in place of the sealed C109 attention object; the pinned v4 object sha
`89fe2b6b...` is unchanged and the C109 fallback switch remains.  Every change
is worker-local; no pinned source, kernel object, weight or configuration is
modified.
"""
if __package__:
    from . import c140_cases as base
else:
    import c140_cases as base

KEY = 'c168'
RUN = 'e2e20261210c168'
SCOPE = 'convrot_ts58_card0_c168'
PARENT = RUN
SECONDS, MARGIN = 14400, 14600
LEASE_MINUTES = 480
STEPS = 50
USE_CACHE = True
DO_DECODE = True
ENTRY = 'c168_worker'
PHASE = 'fifty_step_lean_fused_activation_tik_fa_next_v6'
DISPOSITION = 'LEAN_FIFTY_STEP_FUSED_ACTIVATION_TIK_FA_NEXT_V6'
ADMISSION = 'c168-admission.json'
COMMENT = '8273552598'
NEW_FILES = ('c141_lean_runtime.py', 'fa_next_kernel.py', 'fa_next_v6_kernel.py',
             'c167_activation.py', 'c168_guard.py', 'c168_cases.py',
             'c168_worker.py', 'c168-admission.json')


def manifest():
    names = tuple(dict.fromkeys(tuple(base.manifest()) + NEW_FILES))
    if len(names) != 116 or len(set(names)) != 116:
        raise ValueError('C168 manifest changed')
    return names


def parent():
    return PARENT


def comment():
    return COMMENT
