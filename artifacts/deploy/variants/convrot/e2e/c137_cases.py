"""C137 registration constants for the long-lease single-card full generation retry.

The frozen C124/C135 registry in round43_cases.py is not edited.  C137 adds
its own guard, cases, worker, decode_av.py and the original R124 VAE wrapper to
the inherited 98-file C135 closure.  The single long lease is on dormant
ts-58; no TP, no service, no shared SDK change.
"""
if __package__:
    from . import c135_cases as registry
else:
    import c135_cases as registry

KEY = 'c137'
RUN = 'e2e20261210c137'
SCOPE = 'convrot_ts58_card0_c137'
SECONDS, MARGIN = 23400, 23550
LEASE_MINUTES = 480
ENTRY = 'c137_worker'
COMMENT = '7989509002'
NEW_FILES = ('c137_guard.py', 'c137_cases.py', 'c137_worker.py',
             'decode_av.py', 'vae_decode_r124.py', 'c137-admission.json')


def manifest():
    names = tuple(dict.fromkeys(tuple(registry.manifest()) + NEW_FILES))
    if len(names) != 104 or len(set(names)) != 104:
        raise ValueError('C137 manifest changed')
    return names


def parent():
    return RUN


def comment():
    return COMMENT
