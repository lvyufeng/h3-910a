"""C162 registration constants: four-step lean with the C118 cache and the new fa_next attention kernel.

Same four-step lean forward as C141/C155/C158 (`STEPS=4`, `USE_CACHE=True`,
`DO_DECODE=False`, the C118 process-private immutable bytes cache and the C158
float-status/host-truth plan).  C162 additionally mounts the proven `fa_next`
TIK attention kernel (Br=128, Bc=256, FP32 scores, single FP16 P limb, one PV
MMAD, static tail mask; blockDim 32) as the C109 attention backend and replaces
the bit-exact C140 equality assertions with explicit tolerance comparisons that
record per-step relative RMS and max abs.  The sealed C109 path stays available
as a worker fallback switch.  Every change is worker-local; no pinned source,
kernel object, weight or configuration is modified.
"""
if __package__:
    from . import c140_cases as base
else:
    import c140_cases as base

KEY = 'c162'
RUN = 'e2e20261210c162'
SCOPE = 'convrot_ts58_card0_c162'
PARENT = RUN
SECONDS, MARGIN = 2400, 2600
LEASE_MINUTES = 480
STEPS = 4
USE_CACHE = True
DO_DECODE = False
ENTRY = 'c162_worker'
PHASE = 'four_step_lean_cache_fa_next_attention'
DISPOSITION = 'LEAN_FOUR_STEP_FA_NEXT_CANDIDATE_OBSERVATION_ONLY'
ADMISSION = 'c162-admission.json'
COMMENT = '8155320971'
NEW_FILES = ('c141_lean_runtime.py', 'fa_next_kernel.py', 'c162_guard.py',
             'c162_cases.py', 'c162_worker.py', 'c162-admission.json')


def manifest():
    names = tuple(dict.fromkeys(tuple(base.manifest()) + NEW_FILES))
    if len(names) != 114 or len(set(names)) != 114:
        raise ValueError('C162 manifest changed')
    return names


def parent():
    return PARENT


def comment():
    return COMMENT
