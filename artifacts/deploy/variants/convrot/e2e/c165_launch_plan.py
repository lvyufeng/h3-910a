"""Controller checks for C163 (fifty-step lean cache with the fa_next attention kernel and native AV decode). Never a lease or launch by itself."""
from pathlib import Path

if __package__:
    from . import c140_launch_plan as prior, c165_cases as c165
else:
    import c140_launch_plan as prior
    import c165_cases as c165

source = prior.source
PINS = {'c141_lean_runtime.py': 'd3e80a4b8d3118463146d032050d79506a06a81bc11507f1911ab5d20a79c238', 'c165_guard.py': 'd3fef87a580187b9018a5aaf06f1af0bb86bf7b99cd791091b8dbe2199eae8fd', 'c165_cases.py': '8d631d93ea01352320b541d7009e7436c3dd425df4b2b42b4be652bb43ac5cb8', 'c165-admission.json': 'eaf9db77d86e0752590223ace0aa236029796bcb2b80825b738cb056b6e1e98b', 'fa_next_kernel.py': '9d98cdca61b6b2f67bf8ae3203e8f456870e3f50729bcae0315d922281eebe6c', 'c165_worker.py': '82962efa4ebd2de1c96bc5d89f49d922c3019b8f747878d5e36761e13255db42'}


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
         'c165 root must be the reviewed e2e directory')
    need((c165.RUN, c165.SCOPE, c165.SECONDS, c165.MARGIN, c165.ENTRY, c165.LEASE_MINUTES)
         == ('e2e20261210c165', 'convrot_ts58_card0_c165', 2400, 2600, 'c165_worker', 480),
         'c165 constants')
    need(type(c165.comment()) is str and c165.comment().isdecimal()
         and c165.comment() != 'PENDING_COMMENT', 'c165 preregistration comment')
    base, metadata, env = prior.prepare(cases, root)
    full = c165.manifest()
    need(len(base) == 108 and len(full) == len(set(full)) == 114
         and set(full) == set(base) | set(PINS),
         'c165 manifest mismatch')
    need(len([n for n in full if n.endswith('.json')]) == 14
         and metadata == {n for n in base if n.endswith('.json')},
         'c165 JSON metadata mismatch')
    sources = dict(base)
    for name, pin in PINS.items():
        need(isinstance(pin, str) and len(pin) == 64 and set(pin) != {'P'},
             'c165 pin not final: ' + name)
        raw = source._read(source_path(root, name), 131072)
        need(source.sha(raw) == pin, 'modified c165 source: ' + name)
        sources[name] = pin
    need(set(sources) == set(full) and len(sources) == 114, 'c165 source closure mismatch')
    return {n: sources[n] for n in full}, metadata | {'c165-admission.json'}, env
