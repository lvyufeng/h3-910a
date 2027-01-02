"""Controller checks for C170 (four-step lean with a two-transient-slot store). Never a lease or launch by itself."""
from pathlib import Path

if __package__:
    from . import c140_launch_plan as prior, c170_cases as c170
else:
    import c140_launch_plan as prior
    import c170_cases as c170

source = prior.source
PINS = {
    'c141_lean_runtime.py': 'd3e80a4b8d3118463146d032050d79506a06a81bc11507f1911ab5d20a79c238',
    'fa_next_kernel.py': '9d98cdca61b6b2f67bf8ae3203e8f456870e3f50729bcae0315d922281eebe6c',
    'fa_next_v6_kernel.py': '887e7fec0d1a0329f00c92b7bc9929cc9732ca26992998494eb499aedac87d0e',
    'c167_activation.py': 'de1f8fde2fb4ae42de04f413156c13471219b30fbfd777c5b97fb24162600b2d',
    'stream_two_slot/__init__.py': '303b4db3394f580e8e3ad0afe4eb56ec3ea8a50940caa1727f6eab71300e48bc',
    'stream_two_slot/two_slot.py': 'aad19f52e1c840d9cf6d48b155cc3c29d544709b72f3fa873422142ab0362f48',
    'c170_guard.py': 'a569c630071aec858e6657627db4ab260a5317854529cbe7e04d98da610c09e7',
    'c170_cases.py': '3b810d4157b1f8d5b0e443d149af39c4f8e462b2ec24dfa5a1e92148bc5f0c9c',
    'c170_worker.py': '0b70beb24aa52f6270fa96eb9511d0f37dd2989b47101f2f186c2c4c13763c8d',
    'c170-admission.json': '4030452f9854fae5eda31e6098e809541fea7d395e80879e5f5c18efa14a7705',
}


def source_path(root, name):
    root = Path(root)
    if name == 'vae_decode_r124.py':
        return root.parents[3] / 'diagnostics/round124/NPU_vae_before124.py'
    if name == 'component-identities-323.json':
        return root.parents[1] / 'fastvideo/release_metadata/component-identities-323.json'
    if name == 'fa_next_kernel.py':
        return root.parent / 'fa_next' / 'fa_next_kernel.py'
    if name == 'fa_next_v6_kernel.py':
        return root.parent / 'fa_next' / 'fa_next_v6_kernel.py'
    p = root / name
    return p if p.is_file() else root.parent / name


def prepare(cases, root):
    root = Path(root)
    need = source.need
    need(root.is_absolute() and root.resolve() == Path(source.__file__).resolve().parent,
         'c170 root must be the reviewed e2e directory')
    need((c170.RUN, c170.SCOPE, c170.SECONDS, c170.MARGIN, c170.ENTRY, c170.LEASE_MINUTES)
         == ('e2e20261210c170', 'convrot_ts58_card0_c170', 2400, 2600, 'c170_worker', 480),
         'c170 constants')
    need((c170.KEY, c170.STEPS, c170.USE_CACHE, c170.DO_DECODE)
         == ('c170', 4, True, False), 'c170 scope constants')
    need(c170.PHASE == 'four_step_lean_two_transient_slot_store', 'c170 phase')
    need(type(c170.comment()) is str and c170.comment().isdecimal()
         and c170.comment() != 'PENDING_COMMENT', 'c170 preregistration comment')
    need(c170.comment() == '8296024984', 'c170 registration comment changed')
    base, metadata, env = prior.prepare(cases, root)
    full = c170.manifest()
    need(len(base) == 108 and len(full) == len(set(full)) == 118
         and set(full) == set(base) | set(PINS),
         'c170 manifest mismatch')
    need(len([n for n in full if n.endswith('.json')]) == 14
         and metadata == {n for n in base if n.endswith('.json')},
         'c170 JSON metadata mismatch')
    sources = dict(base)
    for name, pin in PINS.items():
        need(isinstance(pin, str) and len(pin) == 64 and set(pin) != {'P'},
             'c170 pin not final: ' + name)
        raw = source._read(source_path(root, name), 131072)
        need(source.sha(raw) == pin, 'modified c170 source: ' + name)
        sources[name] = pin
    need(set(sources) == set(full) and len(sources) == 118, 'c170 source closure mismatch')
    return {n: sources[n] for n in full}, metadata | {'c170-admission.json'}, env
