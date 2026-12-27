"""C149 registration constants: fine-grained projection-step and block decomposition probe.

The user authorized every pinned-path optimization lever on 2026-12-27.  Before changing
anything, this probe decomposes one 910A block further: it replays the pinned
`block_projections.ResidentProjection.__call__` steps with a device sync after each step
(activation rotation/quantisation, input transpose, kernel launch+sync, output transpose,
dequantisation, word store, concatenation) and times the single global attention call inside
`long_block._once` separately.  No pinned source, kernel, weight or configuration is changed
and no result is adopted.
"""
if __package__:
    from . import c140_cases as base
else:
    import c140_cases as base

KEY = 'c149'
RUN = 'e2e20261210c149'
SCOPE = 'convrot_ts58_card0_c149'
PARENT = RUN
SECONDS, MARGIN = 2400, 2500
LEASE_MINUTES = 480
STEPS = 0
USE_CACHE = False
DO_DECODE = False
ENTRY = 'c149_profile_worker'
PHASE = 'projection_step_and_block_decomposition_probe'
DISPOSITION = 'DIAGNOSTIC_PROBE_NO_CLIP_NO_GENERATION'
ADMISSION = 'c149-admission.json'
COMMENT = '8115112396'
NEW_FILES = ('c141_lean_runtime.py', 'c149_guard.py', 'c149_cases.py',
             'c149_profile_worker.py', 'c149-admission.json')


def manifest():
    names = tuple(dict.fromkeys(tuple(base.manifest()) + NEW_FILES))
    if len(names) != 113 or len(set(names)) != 113:
        raise ValueError('C149 manifest changed')
    return names


def parent():
    return PARENT


def comment():
    return COMMENT
