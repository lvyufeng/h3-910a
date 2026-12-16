"""C135 registration constants for the corrected one registered ts-58 run.

C134 stopped at its gate because the local prereq helper miscounted the inherited manifest;
this separate registration fixes that count, self-checks the worker hash against the gate and
binds the C134 gate-negative receipt. The C124/C123 registry in round43_cases.py stays frozen.
"""
if __package__:
    from . import round43_cases as registry
else:
    import round43_cases as registry

KEY = 'c135'
RUN = 'e2e20261210c135'
SCOPE = 'convrot_ts58_card0_c135'
SECONDS, MARGIN = 2100, 2240
ENTRY = 'c135_worker'
COMMENT = '7763342774'
NEW_FILES = ('c134_refined_certificate.py', 'c135_guard.py', 'c135_cases.py',
             'c135_worker.py', 'c135-admission.json')


def manifest():
    names = tuple(dict.fromkeys(tuple(registry.files('c124')) + NEW_FILES))
    if len(names) != 98 or len(set(names)) != 98:
        raise ValueError('C135 manifest changed')
    return names


def parent():
    return RUN


def comment():
    return COMMENT
