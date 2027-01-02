"""C170 registration constants: four-step lean with a two-transient-slot store.

C170 is the C168 worker/configuration scaled to the C165 four-step diagnostic
scope (`STEPS=4`, `USE_CACHE=True`, `DO_DECODE=False`, `SECONDS=2400`,
`MARGIN=2600`): the C118 process-private immutable bytes cache, no per-transfer
host copy, no per-block isfinite guard, the float-status register plus one
host-side bit-pattern truth check per step, the v3 fused activation TIK kernel
and fa_next v6 attention, with the pinned C140 reference digests retained in
the admission.  The only change relative to C168 is the store memory budget:
a second transient device slot plus asynchronous next-layer H2D prefetch,
mounted as a runtime substitution in `stream_two_slot/`.  Weights, kernels and
arithmetic are unchanged.  Every change is worker-local; no pinned source,
kernel object, weight or configuration is modified.
"""
if __package__:
    from . import c140_cases as base
else:
    import c140_cases as base

KEY = 'c170'
RUN = 'e2e20261210c170'
SCOPE = 'convrot_ts58_card0_c170'
PARENT = RUN
SECONDS, MARGIN = 2400, 2600
LEASE_MINUTES = 480
STEPS = 4
USE_CACHE = True
DO_DECODE = False
ENTRY = 'c170_worker'
PHASE = 'four_step_lean_two_transient_slot_store'
DISPOSITION = 'LEAN_FOUR_STEP_TWO_TRANSIENT_SLOT_STORE'
ADMISSION = 'c170-admission.json'
COMMENT = '8296024984'
NEW_FILES = ('c141_lean_runtime.py', 'fa_next_kernel.py', 'fa_next_v6_kernel.py',
             'c167_activation.py',
             'stream_two_slot/__init__.py', 'stream_two_slot/two_slot.py',
             'c170_guard.py', 'c170_cases.py', 'c170_worker.py',
             'c170-admission.json')


def manifest():
    names = tuple(dict.fromkeys(tuple(base.manifest()) + NEW_FILES))
    if len(names) != 118 or len(set(names)) != 118:
        raise ValueError('C170 manifest changed')
    return names


def parent():
    return PARENT


def comment():
    return COMMENT
