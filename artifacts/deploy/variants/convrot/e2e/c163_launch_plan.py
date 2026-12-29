"""Controller checks for C163 (fifty-step lean cache with the fa_next attention kernel and native AV decode). Never a lease or launch by itself."""
from pathlib import Path

if __package__:
    from . import c140_launch_plan as prior, c163_cases as c163
else:
    import c140_launch_plan as prior
    import c163_cases as c163

source = prior.source
PINS = {'c141_lean_runtime.py': 'd3e80a4b8d3118463146d032050d79506a06a81bc11507f1911ab5d20a79c238', 'c163_guard.py': '9b681eeb4e1c41f3ac016b6f8f970a4150614bb59e52e8a22c4f3ffa15a44ea4', 'c163_cases.py': '3478d4e16c57b984bf3788da477a80fe72c304161ad44a53db91107b40e3a9eb', 'c163-admission.json': 'a2ea59c0a04caafb9e424c61422ccf8fdb225cd7dea16eb63fb06d6dfa23312b', 'c163_worker.py': '128e12399566584808d3b1f2e3f3fa9273b1f8728676f5c322582e1c9d7fe2d9', 'fa_next_kernel.py': '9d98cdca61b6b2f67bf8ae3203e8f456870e3f50729bcae0315d922281eebe6c'}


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
         'c163 root must be the reviewed e2e directory')
    need((c163.RUN, c163.SCOPE, c163.SECONDS, c163.MARGIN, c163.ENTRY, c163.LEASE_MINUTES)
         == ('e2e20261210c163', 'convrot_ts58_card0_c163', 14400, 14600, 'c163_worker', 480),
         'c163 constants')
    need(type(c163.comment()) is str and c163.comment().isdecimal()
         and c163.comment() != 'PENDING_COMMENT', 'c163 preregistration comment')
    base, metadata, env = prior.prepare(cases, root)
    full = c163.manifest()
    need(len(base) == 108 and len(full) == len(set(full)) == 114
         and set(full) == set(base) | set(PINS),
         'c163 manifest mismatch')
    need(len([n for n in full if n.endswith('.json')]) == 14
         and metadata == {n for n in base if n.endswith('.json')},
         'c163 JSON metadata mismatch')
    sources = dict(base)
    for name, pin in PINS.items():
        need(isinstance(pin, str) and len(pin) == 64 and set(pin) != {'P'},
             'c163 pin not final: ' + name)
        raw = source._read(source_path(root, name), 131072)
        need(source.sha(raw) == pin, 'modified c163 source: ' + name)
        sources[name] = pin
    need(set(sources) == set(full) and len(sources) == 114, 'c163 source closure mismatch')
    return {n: sources[n] for n in full}, metadata | {'c163-admission.json'}, env
