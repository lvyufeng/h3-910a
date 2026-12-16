"""Controller checks for C134. Never a lease or launch by itself.

Verifies the C134 registration, the frozen repository copies of the C124 and C123 originals,
the inherited 93-file manifest through the C124 closure, and the five new files against pins.
Returns the full manifest hash map, the JSON metadata names and the producer environment that
c134_launch packages.
"""
from pathlib import Path

if __package__:
    from . import c124_launch_plan as prior, c134_cases as c134
else:
    import c124_launch_plan as prior
    import c134_cases as c134

source = prior.source
PINS = {
    'c134_refined_certificate.py': 'e8a15cb8c43a51d95435e0d8aababed257cbbf57abed4c61bb39f9ed1d5f5a6e',
    'c134_guard.py': 'cd8e25d24e774f1a3ff858e06bdf31a911646176318b44c898c5106d90ff1c37',
    'c134_cases.py': 'dc63b08e3c484f02ceba72075ae6ce1f47119ece2043ee95b2cf96fc13e62adc',
    'c134_worker.py': '5a993c4f1ff52ccc6cc7b14229f2b6c3565c0f855bea66694569fc45f442d30b',
    'c134-admission.json': '7340a820af24fc67a32a4dcf9b0951c335f0dff38089b1c49a8d872a77775a06',
}
C124_PINS = {
    'c124_readback_20261215/execution-gate.json': '3cc8352564646c40927717b4af7884faa7612cab87b42d6b330700efde9fc195',
    'c124_readback_20261215/walk-0.json': '98a7c3b48381729270f716863e26294ec77f4d22e1d29c416e272292f17725ad',
    'c124_readback_20261215/walk-1.json': 'bd6032078d69d17dce07ad5b7096b31b278102cbaa0b61186eac669cfccd6221',
    'c124_readback_20261215/walk-2.json': '1bc7b874ebb31f2c7daac2f6861e270942b8c0b648ae445bfe64258cc7a748f8',
    'ts58_c124_20261210.json': '39f03cf173f7091b52f115b63ffa256968b2990bfd3900541a2d979331d90ca5',
}


def prepare(cases, root):
    root = Path(root)
    need = source.need
    need(root.is_absolute() and root.resolve() == Path(source.__file__).resolve().parent,
         'C134 root must be the reviewed e2e directory')
    need((c134.RUN, c134.SCOPE, c134.SECONDS, c134.MARGIN, c134.ENTRY)
         == ('e2e20261210c134', 'convrot_ts58_card0_c134', 2100, 2240, 'c134_worker'),
         'C134 constants')
    need(type(c134.comment()) is str and c134.comment().isdecimal() and c134.comment() != 'PENDING_COMMENT'
         and c134.comment() not in {cases.comment(k) for k in cases.CASES},
         'C134 preregistration comment')
    base, metadata, env = prior.prepare(cases, root)
    inherited = cases.files('c124')
    full = c134.manifest()
    need(len(inherited) == 93 and set(base) == set(inherited)
         and tuple(full) == tuple(dict.fromkeys(tuple(inherited) + c134.NEW_FILES))
         and len(full) == len(set(full)) == 98
         and set(full) == set(inherited) | set(PINS),
         'C134 manifest mismatch')
    need(len([i for i in full if i.endswith('.json')]) == 12
         and set(metadata) == {n for n in inherited if n.endswith('.json')},
         'C134 JSON metadata mismatch')
    for name, pin in PINS.items():
        need(len(pin) == 64 and source.sha(source.source_path(root, name).read_bytes()) == pin,
             'modified C134 source: ' + name)
    for name, pin in C124_PINS.items():
        need(source.sha(source._read(root / name, 1 << 20)) == pin,
             'missing C124 original: ' + name)
    r124 = source._object(source._read(root / 'ts58_c124_20261210.json', 1 << 20))
    need(r124['run_id'] == 'e2e20261210c124' and r124['completed'] is True
         and r124['phase'] == 'diagnostic_only_no_third_return'
         and r124['disposition'] == 'REVIEW_ONLY' and r124.get('error') is None
         and r124['request_sha256'] == '868ff31c3f8a699d43aaa91e0f7199c651ec858538a4b0dad61c3c4c6b3cafb1'
         and r124['model_hash'] == 'e889202c41dafb67b10d67b97f0d8541508036a6090af23425a5c2615d03c47a'
         and r124['actual_positive_model_returns'] == r124['sampler_updates'] == 2
         and r124['completed_clips'] == 0 and r124['production_admitted'] is False
         and r124['cuda_compared'] is False and r124['generation_nfe'] is None
         and r124['diagnostic']['all_bounds_within_limit'] is True, 'C124 evidence not qualified')
    return {**base, **PINS}, metadata | {'c134-admission.json'}, env
