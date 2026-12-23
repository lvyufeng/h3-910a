"""C139 registration constants for the long-lease single-card full generation retry.

The frozen C124/C135 registry in round43_cases.py is not edited.  C139 adds
its own guard, cases, worker, decode_av_c139.py and the original R124 VAE wrapper to
the inherited 98-file C135 closure.  The single long lease is on dormant
ts-58; no TP, no service, no shared SDK change.
"""
if __package__:
    from . import c135_cases as registry
else:
    import c135_cases as registry

KEY = 'c139'
RUN = 'e2e20261210c139'
SCOPE = 'convrot_ts58_card0_c139'
SECONDS, MARGIN = 23400, 23550
LEASE_MINUTES = 480
ENTRY = 'c139_worker'
COMMENT = '8005874951'
NEW_FILES = ('c139_guard.py', 'c139_cases.py', 'c139_worker.py',
             'decode_av_c139.py', 'vae_decode_r124.py', 'c139-admission.json')


def manifest():
    names = tuple(dict.fromkeys(tuple(registry.manifest()) + NEW_FILES))
    if len(names) != 104 or len(set(names)) != 104:
        raise ValueError('C139 manifest changed')
    return names


def parent():
    return RUN


def comment():
    return COMMENT
