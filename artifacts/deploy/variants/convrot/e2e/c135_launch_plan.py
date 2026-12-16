"""Controller checks for C135 (corrected C134 gate). Never a lease or launch by itself.

Verifies the C135 registration, the frozen repository copies of the C124/C123 originals, the C134
gate-negative originals, the inherited 93-file manifest through the C124 closure, and the five
new files against pins. Returns the full manifest hash map, JSON metadata names and env.
"""
from pathlib import Path

if __package__:
    from . import c124_launch_plan as prior, c135_cases as c135
else:
    import c124_launch_plan as prior
    import c135_cases as c135

source = prior.source
PINS = {
    'c134_refined_certificate.py': 'e8a15cb8c43a51d95435e0d8aababed257cbbf57abed4c61bb39f9ed1d5f5a6e',
    'c135_guard.py': '8cfd9657a260b8001a9f9c56dfde5bfc895423b1bea397c48b596c26cf99a341',
    'c135_cases.py': '3a7faad26edc2c27247301ecb367e26ac69021891ef025887578d901270b92ba',
    'c135_worker.py': 'bd38ce282a141e40eb4fb2720a616387dc5c837ea2722e57a779aad4302172af',
    'c135-admission.json': '089d1162e601ba0f8ebe156b304e64db3c69d9979e0f016412fb1eed64a6002f',
}
C124_PINS = {
    'c124_readback_20261215/execution-gate.json': '3cc8352564646c40927717b4af7884faa7612cab87b42d6b330700efde9fc195',
    'c124_readback_20261215/walk-0.json': '98a7c3b48381729270f716863e26294ec77f4d22e1d29c416e272292f17725ad',
    'c124_readback_20261215/walk-1.json': 'bd6032078d69d17dce07ad5b7096b31b278102cbaa0b61186eac669cfccd6221',
    'c124_readback_20261215/walk-2.json': '1bc7b874ebb31f2c7daac2f6861e270942b8c0b648ae445bfe64258cc7a748f8',
    'ts58_c124_20261210.json': '39f03cf173f7091b52f115b63ffa256968b2990bfd3900541a2d979331d90ca5',
}
C134_PINS = {
    'c134_readback_20261216/execution-gate.json': 'c4c6ef159afe18b906956379fbe6cbe938911e968248d8a1e3def2e33bb4257f',
    'c134_readback_20261216/receipt.json': '8fb1f6bcad355ef44ef5740c73e7690919e143599b67ca0e4f1dc5db77217782',
}


def prepare(cases, root):
    root = Path(root)
    need = source.need
    need(root.is_absolute() and root.resolve() == Path(source.__file__).resolve().parent,
         'C135 root must be the reviewed e2e directory')
    need((c135.RUN, c135.SCOPE, c135.SECONDS, c135.MARGIN, c135.ENTRY)
         == ('e2e20261210c135', 'convrot_ts58_card0_c135', 2100, 2240, 'c135_worker'),
         'C135 constants')
    need(type(c135.comment()) is str and c135.comment().isdecimal() and c135.comment() != 'PENDING_COMMENT'
         and c135.comment() not in {cases.comment(k) for k in cases.CASES},
         'C135 preregistration comment')
    base, metadata, env = prior.prepare(cases, root)
    inherited = cases.files('c124')
    full = c135.manifest()
    need(len(inherited) == 93 and set(base) == set(inherited)
         and tuple(full) == tuple(dict.fromkeys(tuple(inherited) + c135.NEW_FILES))
         and len(full) == len(set(full)) == 98
         and set(full) == set(inherited) | set(PINS),
         'C135 manifest mismatch')
    need(len([i for i in full if i.endswith('.json')]) == 12
         and set(metadata) == {n for n in inherited if n.endswith('.json')},
         'C135 JSON metadata mismatch')
    for name, pin in PINS.items():
        need(len(pin) == 64 and source.sha(source.source_path(root, name).read_bytes()) == pin,
             'modified C135 source: ' + name)
    for name, pin in C124_PINS.items():
        need(source.sha(source._read(root / name, 1 << 20)) == pin,
             'missing C124 original: ' + name)
    for name, pin in C134_PINS.items():
        need(source.sha(source._read(root / name, 1 << 20)) == pin,
             'missing C134 gate-negative original: ' + name)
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
    r134 = source._object(source._read(root / 'c134_readback_20261216/receipt.json', 1 << 20))
    need(r134['run_id'] == 'e2e20261210c134' and r134['completed'] is False
         and r134['phase'] == 'gate' and r134['error'] == 'wrong C134 manifest'
         and r134['actual_positive_model_returns'] == r134['sampler_updates'] == 0
         and r134['completed_clips'] == 0 and r134['steps'] == []
         and r134['request_sha256'] == '868ff31c3f8a699d43aaa91e0f7199c651ec858538a4b0dad61c3c4c6b3cafb1'
         and r134['model_hash'] == 'e889202c41dafb67b10d67b97f0d8541508036a6090af23425a5c2615d03c47a',
         'C134 gate-negative not qualified')
    return {**base, **PINS}, metadata | {'c135-admission.json'}, env
