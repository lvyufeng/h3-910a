"""C134 registration constants for the one registered ts-58 run.

The C124/C123 registry in round43_cases.py is frozen (its hash is part of the C124
closure); C134 therefore registers itself here instead of appending to that file.
These values bind a run to its GitHub preregistration comment and manifest, but they
are not authority: a fresh FREE ts-58 lease and the signed execution-gate are.
"""
if __package__:
    from . import round43_cases as registry
else:
    import round43_cases as registry

KEY = 'c134'
RUN = 'e2e20261210c134'
SCOPE = 'convrot_ts58_card0_c134'
SECONDS, MARGIN = 2100, 2240
ENTRY = 'c134_worker'
COMMENT = '7759210978'
NEW_FILES = ('c134_refined_certificate.py', 'c134_guard.py', 'c134_cases.py',
             'c134_worker.py', 'c134-admission.json')


def manifest():
    names = tuple(dict.fromkeys(tuple(registry.files('c124')) + NEW_FILES))
    if len(names) != 98 or len(set(names)) != 98:
        raise ValueError('C134 manifest changed')
    return names


def parent():
    return RUN


def comment():
    return COMMENT
