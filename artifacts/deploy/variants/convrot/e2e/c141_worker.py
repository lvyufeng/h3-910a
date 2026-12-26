"""C141 four-step lean forward equivalence and timing

Same request/weights/routes as C140; only per-layer diagnostic audit is removed. Diagnostic only.
"""
from __future__ import annotations
import json

if __package__:
    from . import c141_cases as cases, c141_guard as guard, c141_lean_runtime as runtime
else:
    import c141_cases as cases
    import c141_guard as guard
    import c141_lean_runtime as runtime

NEW_PINS = {'c141_lean_runtime.py': 'd3e80a4b8d3118463146d032050d79506a06a81bc11507f1911ab5d20a79c238', 'c141_guard.py': '7afcc5cb17df838bc7c13c7ea4f2d21d6cf7f0ac9b3222bb0d31f0c06d910ce7', 'c141_cases.py': 'ba343193c88e1fe2b8bf031f7874c0c1c5e14ae79444961130a66796642fe9b2', 'c141-admission.json': '64feb0b40197e5c2c23012157caeef586c563c0b01f2edb03e42875c4f4469e1'}
ADMISSION_SHA = '64feb0b40197e5c2c23012157caeef586c563c0b01f2edb03e42875c4f4469e1'
PLAN = json.loads('{"c140_reference":{"clip_sha256":"bca2354b5c949f766807cc25b60013a9fde4c2a8f85494d18521f68faa1f7165","gate":"6754d35b7c5bc30aabd786a1511087e69f68c9c6b4a07fa74e0f044364923a6e","receipt":"d4a4c47ec90b8ab5b5c196da60894c4864321e00336f9dd5fa38b9227ffb58b6"},"cache":"none","diagnostics":"removed_full_key_refs_sampled_lse_whole_digests_pad_poison_per_layer_hashes","equivalence":"four_step_transitions_walk_outputs_final_live_and_refined_sites_equal_pinned_C140","model_hash":"e889202c41dafb67b10d67b97f0d8541508036a6090af23425a5c2615d03c47a","request_sha256":"868ff31c3f8a699d43aaa91e0f7199c651ec858538a4b0dad61c3c4c6b3cafb1","scope":"c141-four-step-lean-forward-diagnostic","steps":4,"terminal_decode":"none"}')


if __name__ == '__main__':
    raise SystemExit(runtime.worker_main(cases, guard, __file__, new_pins=NEW_PINS,
                                         plan=PLAN, admission_sha=ADMISSION_SHA))
