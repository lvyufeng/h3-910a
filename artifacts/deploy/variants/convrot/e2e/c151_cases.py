"""C151 registration constants: cheap-finiteness-guard candidate for the attention path.

C150 showed the sealed fa_v1 C109 kernel is only 0.497 s of the 1.009 s attention call
while four `isfinite().all()` validation checks cost 0.789 s per block (about 39 percent
of a 2.03 s block).  Those checks never participate in a numeric result.  This probe
measures equivalent single-pass formulations on the real captured q/k/v tensors, then
runs the baseline attention call and a candidate with the cheaper guards on the same
tensors and compares wall time and output digests.  No pinned source, kernel, weight or
configuration is modified; the candidate lives only in this diagnostic worker.
"""
if __package__:
    from . import c140_cases as base
else:
    import c140_cases as base

KEY = 'c151'
RUN = 'e2e20261210c151'
SCOPE = 'convrot_ts58_card0_c151'
PARENT = 'e2e20261210c149'
SECONDS, MARGIN = 2400, 2500
LEASE_MINUTES = 480
STEPS = 0
USE_CACHE = False
DO_DECODE = False
ENTRY = 'c151_guard_worker'
PHASE = 'cheap_finiteness_guard_candidate_probe'
DISPOSITION = 'DIAGNOSTIC_PROBE_NO_CLIP_NO_GENERATION'
ADMISSION = 'c151-admission.json'
COMMENT = '8115707940'
NEW_FILES = ('c141_lean_runtime.py', 'c151_guard.py', 'c151_cases.py',
             'c151_guard_worker.py', 'c151-admission.json')


def manifest():
    names = tuple(dict.fromkeys(tuple(base.manifest()) + NEW_FILES))
    if len(names) != 113 or len(set(names)) != 113:
        raise ValueError('C151 manifest changed')
    return names


def parent():
    return PARENT


def comment():
    return COMMENT
