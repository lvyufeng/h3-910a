"""C154 registration constants: eliminate the per-transfer host copy in the C118 bytes cache.

The stream-pack analysis of C142 shows the 10.52 s/step "temporary copy + H2D" is only
1.03 s/step of real H2D (about 15 GB/s); the remaining about 9.49 s/step (about 474 s per
clip) is `immutable_pack_cache._BytesCache.transfer` doing `temp = bytearray(ent.payload)`
before every `_put`, because torch.frombuffer wants a writable buffer.  The payload is
byte-identical on every step, so the copy is pure overhead.

This probe times the current transfer and a no-copy candidate that hands `_put` a buffer
built once, on the real store and the real packed payload of one transient block, and
checks that the device content of both arms is identical.  No pinned source, kernel,
weight or configuration is modified; the candidate lives only in this worker.
"""
if __package__:
    from . import c140_cases as base
else:
    import c140_cases as base

KEY = 'c154'
RUN = 'e2e20261210c154'
SCOPE = 'convrot_ts58_card0_c154'
PARENT = RUN
SECONDS, MARGIN = 2400, 2500
LEASE_MINUTES = 480
STEPS = 0
USE_CACHE = False
DO_DECODE = False
ENTRY = 'c154_transfer_worker'
PHASE = 'cache_transfer_copy_elimination_probe'
DISPOSITION = 'DIAGNOSTIC_PROBE_NO_CLIP_NO_GENERATION'
ADMISSION = 'c154-admission.json'
COMMENT = '8134228835'
NEW_FILES = ('c141_lean_runtime.py', 'c154_guard.py', 'c154_cases.py',
             'c154_transfer_worker.py', 'c154-admission.json')


def manifest():
    names = tuple(dict.fromkeys(tuple(base.manifest()) + NEW_FILES))
    if len(names) != 113 or len(set(names)) != 113:
        raise ValueError('C154 manifest changed')
    return names


def parent():
    return PARENT


def comment():
    return COMMENT
