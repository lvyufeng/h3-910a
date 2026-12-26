"""C142 fifty-step lean + host pack cache + native AV decode

Same request/weights/routes and decode as C140; only per-layer audit is removed and the C118 immutable host pack cache is added. Diagnostic only.
"""
from __future__ import annotations
import json

if __package__:
    from . import c142_cases as cases, c142_guard as guard, c141_lean_runtime as runtime
else:
    import c142_cases as cases
    import c142_guard as guard
    import c141_lean_runtime as runtime

NEW_PINS = {'c141_lean_runtime.py': 'd3e80a4b8d3118463146d032050d79506a06a81bc11507f1911ab5d20a79c238', 'c142_guard.py': 'fe3059cf3be148f73cae3ec6b21468e43794bccb0c93b5d732e7681c4a3687ba', 'c142_cases.py': 'f0730356c6c9fa238e9de1b56594619fe96b608faf35dc2ad80ee82d4712c746', 'c142-admission.json': '03a82522cc122b2367c8b435a95f8dfca7246c534601f93f307e8a0668f4328f'}
ADMISSION_SHA = '03a82522cc122b2367c8b435a95f8dfca7246c534601f93f307e8a0668f4328f'
PLAN = json.loads('{"audio_convolution":"c111_c115_exact_fp32_convolution_routing","c140_reference":{"clip_sha256":"bca2354b5c949f766807cc25b60013a9fde4c2a8f85494d18521f68faa1f7165","gate":"6754d35b7c5bc30aabd786a1511087e69f68c9c6b4a07fa74e0f044364923a6e","receipt":"d4a4c47ec90b8ab5b5c196da60894c4864321e00336f9dd5fa38b9227ffb58b6"},"cache":"c118_process_private_immutable_bytes_40_transient_blocks","diagnostics":"removed_full_key_refs_sampled_lse_whole_digests_pad_poison_per_layer_hashes","equivalence":"fifty_step_transitions_terminal_rows_media_and_clip_sha256_equal_pinned_C140","model_hash":"e889202c41dafb67b10d67b97f0d8541508036a6090af23425a5c2615d03c47a","request_sha256":"868ff31c3f8a699d43aaa91e0f7199c651ec858538a4b0dad61c3c4c6b3cafb1","scope":"c142-fifty-step-lean-host-cache-native-av-decode","steps":50,"terminal_decode":"decode_av_private_native_decode_v1_h264_aac"}')


if __name__ == '__main__':
    raise SystemExit(runtime.worker_main(cases, guard, __file__, new_pins=NEW_PINS,
                                         plan=PLAN, admission_sha=ADMISSION_SHA))
