"""Controller checks for C163 (fifty-step lean cache with the fa_next attention kernel and native AV decode). Never a lease or launch by itself."""
from pathlib import Path

if __package__:
    from . import c140_launch_plan as prior, c164_cases as c164
else:
    import c140_launch_plan as prior
    import c164_cases as c164

source = prior.source
PINS = {'c141_lean_runtime.py': 'd3e80a4b8d3118463146d032050d79506a06a81bc11507f1911ab5d20a79c238', 'c164_guard.py': '32ca299d61e2aa3fe78fe46be5b312dc2830c95aeab5ad78c0819a8b74dc7810', 'c164_cases.py': '563d50f3a90e4f039c0ff38de874cc035dfb73bf89b25df693494f6bfaa26325', 'c164-admission.json': '7d29f613d038b7d14e64ef651cafc4bbad3da14b668751e94da215d7f58d3f5c', 'fa_next_kernel.py': '9d98cdca61b6b2f67bf8ae3203e8f456870e3f50729bcae0315d922281eebe6c', 'c164_worker.py': 'e50bf415cdf81f2c105488a89d50b36bb0e442154caf74a11abd8cab4a3e1545'}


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
         'c164 root must be the reviewed e2e directory')
    need((c164.RUN, c164.SCOPE, c164.SECONDS, c164.MARGIN, c164.ENTRY, c164.LEASE_MINUTES)
         == ('e2e20261210c164', 'convrot_ts58_card0_c164', 2400, 2600, 'c164_worker', 480),
         'c164 constants')
    need(type(c164.comment()) is str and c164.comment().isdecimal()
         and c164.comment() != 'PENDING_COMMENT', 'c164 preregistration comment')
    base, metadata, env = prior.prepare(cases, root)
    full = c164.manifest()
    need(len(base) == 108 and len(full) == len(set(full)) == 114
         and set(full) == set(base) | set(PINS),
         'c164 manifest mismatch')
    need(len([n for n in full if n.endswith('.json')]) == 14
         and metadata == {n for n in base if n.endswith('.json')},
         'c164 JSON metadata mismatch')
    sources = dict(base)
    for name, pin in PINS.items():
        need(isinstance(pin, str) and len(pin) == 64 and set(pin) != {'P'},
             'c164 pin not final: ' + name)
        raw = source._read(source_path(root, name), 131072)
        need(source.sha(raw) == pin, 'modified c164 source: ' + name)
        sources[name] = pin
    need(set(sources) == set(full) and len(sources) == 114, 'c164 source closure mismatch')
    return {n: sources[n] for n in full}, metadata | {'c164-admission.json'}, env
