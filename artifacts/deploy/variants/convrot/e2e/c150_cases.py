"""C150 registration constants: attention-path step decomposition probe.

C149 showed the single global attention call is 1.004 s of a 1.759 s 910A block (57
percent) and that this figure covers the whole `lean_attention` path, not just the sealed
fa_v1 C109 kernel: the domain guard (q/k/v finiteness checks, the scaled-Q copy and the
C134 refined certificate) plus `raw_call` (three copy_to_nz layout conversions, two NaN
fills, the fenced kernel launch, the unpack and the output checks).  This probe replays
those steps on the real captured q/k/v of one block with a device sync after each step.
No pinned source, kernel, weight or configuration is modified and nothing is adopted.
"""
if __package__:
    from . import c140_cases as base
else:
    import c140_cases as base

KEY = 'c150'
RUN = 'e2e20261210c150'
SCOPE = 'convrot_ts58_card0_c150'
PARENT = 'e2e20261210c149'
SECONDS, MARGIN = 2400, 2500
LEASE_MINUTES = 480
STEPS = 0
USE_CACHE = False
DO_DECODE = False
ENTRY = 'c150_attention_worker'
PHASE = 'attention_path_step_decomposition_probe'
DISPOSITION = 'DIAGNOSTIC_PROBE_NO_CLIP_NO_GENERATION'
ADMISSION = 'c150-admission.json'
COMMENT = '8115419832'
NEW_FILES = ('c141_lean_runtime.py', 'c150_guard.py', 'c150_cases.py',
             'c150_attention_worker.py', 'c150-admission.json')


def manifest():
    names = tuple(dict.fromkeys(tuple(base.manifest()) + NEW_FILES))
    if len(names) != 113 or len(set(names)) != 113:
        raise ValueError('C150 manifest changed')
    return names


def parent():
    return PARENT


def comment():
    return COMMENT
