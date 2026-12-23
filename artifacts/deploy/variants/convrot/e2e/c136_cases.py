"""C136 registration constants for the long-lease single-card full generation.

The frozen C124/C135 registry in round43_cases.py is not edited.  C136 adds
its own guard, cases, worker, decode_av.py and the original R124 VAE wrapper to
the inherited 98-file C135 closure.  The single long lease is on dormant
ts-58; no TP, no service, no shared SDK change.
"""
if __package__:
    from . import c135_cases as registry
else:
    import c135_cases as registry

KEY = 'c136'
RUN = 'e2e20261210c136'
SCOPE = 'convrot_ts58_card0_c136'
SECONDS, MARGIN = 23400, 23550
LEASE_MINUTES = 480
ENTRY = 'c136_worker'
COMMENT = '7982250834'
NEW_FILES = ('c136_guard.py', 'c136_cases.py', 'c136_worker.py',
             'decode_av.py', 'vae_decode_r124.py', 'c136-admission.json')


def manifest():
    names = tuple(dict.fromkeys(tuple(registry.manifest()) + NEW_FILES))
    if len(names) != 104 or len(set(names)) != 104:
        raise ValueError('C136 manifest changed')
    return names


def parent():
    return RUN


def comment():
    return COMMENT
