"""C163 registration constants: fifty-step lean with the C118 cache, fa_next attention and native AV decode.

Same fifty-step lean forward plus native AV decode as C142 (`STEPS=50`,
`USE_CACHE=True`, `DO_DECODE=True`, the C118 process-private immutable bytes cache
and the C158 float-status/host-truth plan).  C163 additionally mounts the proven `fa_next`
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

KEY = 'c163'
RUN = 'e2e20261210c163'
SCOPE = 'convrot_ts58_card0_c163'
PARENT = RUN
SECONDS, MARGIN = 14400, 14600
LEASE_MINUTES = 480
STEPS = 50
USE_CACHE = True
DO_DECODE = True
ENTRY = 'c163_worker'
PHASE = 'fifty_step_lean_cache_fa_next_attention_native_av_decode'
DISPOSITION = 'LEAN_FIFTY_STEP_FA_NEXT_CANDIDATE_OBSERVATION_ONLY'
ADMISSION = 'c163-admission.json'
COMMENT = '8175611271'
NEW_FILES = ('c141_lean_runtime.py', 'fa_next_kernel.py', 'c163_guard.py',
             'c163_cases.py', 'c163_worker.py', 'c163-admission.json')


def manifest():
    names = tuple(dict.fromkeys(tuple(base.manifest()) + NEW_FILES))
    if len(names) != 114 or len(set(names)) != 114:
        raise ValueError('C163 manifest changed')
    return names


def parent():
    return PARENT


def comment():
    return COMMENT
