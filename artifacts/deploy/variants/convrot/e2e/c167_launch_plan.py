"""Controller checks for C167 (four-step lean A/B with the v3 fused activation TIK kernel as a projection-path runtime substitution). Never a lease or launch by itself."""
from pathlib import Path

if __package__:
    from . import c140_launch_plan as prior, c167_cases as c167
else:
    import c140_launch_plan as prior
    import c167_cases as c167

source = prior.source
PINS = {'c141_lean_runtime.py': 'd3e80a4b8d3118463146d032050d79506a06a81bc11507f1911ab5d20a79c238', 'fa_next_kernel.py': '9d98cdca61b6b2f67bf8ae3203e8f456870e3f50729bcae0315d922281eebe6c', 'c167_activation.py': 'de1f8fde2fb4ae42de04f413156c13471219b30fbfd777c5b97fb24162600b2d', 'c167_guard.py': 'c774c09edd193d5ef5dbca14bbc3a95ed2b69ce98f414cddf1d00aa603c39712', 'c167_cases.py': '4e47f35ffcd938331d3bf0279590a6f271546ef8b643ef487a76f042a48ff10c', 'c167_worker.py': 'f104bb4178766c343cd756e3b7c39c55caaed39ae7763e12425e723376b47288', 'c167-admission.json': '6d8a2b242c1afdc9f7f5b1646988653033fc8a3178e6f853baada2f1c5cbf980'}


def source_path(root, name):
    root = Path(root)
    if name == 'vae_decode_r124.py':
        return root.parents[3] / 'diagnostics/round124/NPU_vae_before124.py'
    if name == 'component-identities-323.json':
        return root.parents[1] / 'fastvideo/release_metadata/component-identities-323.json'
    if name == 'fa_next_kernel.py':
        return root.parent / 'fa_next' / 'fa_next_kernel.py'
    p = root / name
    return p if p.is_file() else root.parent / name


def prepare(cases, root):
    root = Path(root)
    need = source.need
    need(root.is_absolute() and root.resolve() == Path(source.__file__).resolve().parent,
         'c167 root must be the reviewed e2e directory')
    need((c167.RUN, c167.SCOPE, c167.SECONDS, c167.MARGIN, c167.ENTRY, c167.LEASE_MINUTES)
         == ('e2e20261210c167', 'convrot_ts58_card0_c167', 2400, 2600, 'c167_worker', 480),
         'c167 constants')
    need(type(c167.comment()) is str and c167.comment().isdecimal()
         and c167.comment() != 'PENDING_COMMENT', 'c167 preregistration comment')
    need(c167.comment() == '8218047179', 'c167 registration comment changed')
    base, metadata, env = prior.prepare(cases, root)
    full = c167.manifest()
    need(len(base) == 108 and len(full) == len(set(full)) == 115
         and set(full) == set(base) | set(PINS),
         'c167 manifest mismatch')
    need(len([n for n in full if n.endswith('.json')]) == 14
         and metadata == {n for n in base if n.endswith('.json')},
         'c167 JSON metadata mismatch')
    sources = dict(base)
    for name, pin in PINS.items():
        need(isinstance(pin, str) and len(pin) == 64 and set(pin) != {'P'},
             'c167 pin not final: ' + name)
        raw = source._read(source_path(root, name), 131072)
        need(source.sha(raw) == pin, 'modified c167 source: ' + name)
        sources[name] = pin
    need(set(sources) == set(full) and len(sources) == 115, 'c167 source closure mismatch')
    return {n: sources[n] for n in full}, metadata | {'c167-admission.json'}, env
