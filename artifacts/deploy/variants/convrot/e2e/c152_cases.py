"""C152 registration constants: validated fast finiteness guard and faithful A/B probe.

C151 rejected the candidate because `abs().amax() <= 65504` and `vector_norm` accepted a
planted inf and a planted NaN on this 910A, and because my hand-written raw_call replica
produced different output digests.  C152 therefore (a) validates further single-pass
formulations against planted inf/NaN values and records the raw reduction scalars, and
(b) runs a control A/B (baseline versus baseline) next to the candidate A/B, with both
arms calling the real production `p.fused.raw_call`, so run-to-run kernel nondeterminism
can be separated from a real output difference.  No pinned source, kernel, weight or
configuration is modified.
"""
if __package__:
    from . import c140_cases as base
else:
    import c140_cases as base

KEY = 'c152'
RUN = 'e2e20261210c152'
SCOPE = 'convrot_ts58_card0_c152'
PARENT = 'e2e20261210c152'
SECONDS, MARGIN = 2400, 2500
LEASE_MINUTES = 480
STEPS = 0
USE_CACHE = False
DO_DECODE = False
ENTRY = 'c152_validate_worker'
PHASE = 'validated_finiteness_guard_and_faithful_ab_probe'
DISPOSITION = 'DIAGNOSTIC_PROBE_NO_CLIP_NO_GENERATION'
ADMISSION = 'c152-admission.json'
COMMENT = '8116090025'
NEW_FILES = ('c141_lean_runtime.py', 'c152_guard.py', 'c152_cases.py',
             'c152_validate_worker.py', 'c152-admission.json')


def manifest():
    names = tuple(dict.fromkeys(tuple(base.manifest()) + NEW_FILES))
    if len(names) != 113 or len(set(names)) != 113:
        raise ValueError('C152 manifest changed')
    return names


def parent():
    return PARENT


def comment():
    return COMMENT
