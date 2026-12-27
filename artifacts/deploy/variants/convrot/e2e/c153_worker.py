"""C153 four-step lean candidate: the C135 domain guard without the scaled-Q finiteness check.

SCALE = 1/sqrt(128) = 0.08838834764831843, so for finite q the scaled query satisfies
|s| = |q| * SCALE <= 65504 * 0.0884 = 5790 < 65504: the scaled-Q finiteness check cannot
fail when q is finite, and C152 measured it at 0.156 s per block.

The candidate is a runtime substitution inside this worker only: `_CandidateProxy`
overrides `c135_worker._FusedProxy.domain` with the same guard minus that one check, so no
inherited source, kernel, weight or configuration is modified.  The run is the same
four-step lean forward as C141, so every walk output, step transition, final live row and
refined site is compared with the pinned C140 reference; any numeric difference fails the
run.  Diagnostic only: no clip, no decode, no cache.
"""
from __future__ import annotations

import json
import time

if __package__:
    from . import c123_native_prefix as p, c153_cases as cases, c153_guard as guard
    from . import c141_lean_runtime as runtime
else:
    import c123_native_prefix as p
    import c153_cases as cases
    import c153_guard as guard
    import c141_lean_runtime as runtime

NEW_PINS = {'c141_lean_runtime.py': 'd3e80a4b8d3118463146d032050d79506a06a81bc11507f1911ab5d20a79c238', 'c153_guard.py': 'c69d4a92ea60c9de3543622d97447bd203143aeecaf141ec3d3183f13701cbda', 'c153_cases.py': 'eb607659c42dce89a5e6081d8f345fd936691bebc835f50164d260c8e9e711ef', 'c153-admission.json': '22b496bdb89a7faa10200da39092b5d1d895d9859d53516b57398e0276819060'}
ADMISSION_SHA = '22b496bdb89a7faa10200da39092b5d1d895d9859d53516b57398e0276819060'
PLAN = json.loads('{"authorization":"user_authorized_all_pinned_path_levers_2026-12-27","c140_reference":{"clip_sha256":"bca2354b5c949f766807cc25b60013a9fde4c2a8f85494d18521f68faa1f7165","gate":"6754d35b7c5bc30aabd786a1511087e69f68c9c6b4a07fa74e0f044364923a6e","receipt":"d4a4c47ec90b8ab5b5c196da60894c4864321e00336f9dd5fa38b9227ffb58b6"},"cache":"none","change":"removed_one_line_scaled_q_finiteness_check_in_c135_worker_domain_guard","equivalence":"four_step_transitions_walk_outputs_final_live_and_refined_sites_equal_pinned_C140","expected_gain":"0.156 s per block measured by C152","model_hash":"e889202c41dafb67b10d67b97f0d8541508036a6090af23425a5c2615d03c47a","production_admitted":false,"proof":"SCALE=0.08838834764831843 so |s|<=5790<65504 for finite q; check cannot fail","request_sha256":"868ff31c3f8a699d43aaa91e0f7199c651ec858538a4b0dad61c3c4c6b3cafb1","scope":"c153-four-step-lean-without-redundant-scaled-q-check","steps":4,"terminal_decode":"none"}\n')

class _CandidateProxy(runtime.w135._FusedProxy):
    """Same C135 domain guard, without the provably redundant scaled-Q finiteness check."""

    def domain(self, op, q, k, v, n_pad, row):
        t = op.t
        p.need(n_pad == 2 and op.guard() and all(
            x.shape == p.core.raw.G.shape and x.device == t.device('npu:0')
            and x.dtype == t.float16 and x.is_contiguous() and bool(x.isfinite().all())
            for x in (q, k, v)), 'wrong QKV')
        s = (q * p.core.raw.q65.SCALE).contiguous()
        report = row['domain'] = {}

        def check():
            p.need(op.guard() is True and time.monotonic() < self.deadline - 15
                   and t.npu.current_device() == 0
                   and int(t.npu.current_stream().npu_stream) == op.stream,
                   'expired or changed stream')

        def prepare():
            p.ls._memory(t, runtime.w135.CERT_RESERVE_BYTES, p.ref.RESERVE, p.ref.LIMIT)

        runtime.refined.certify(t, s, k, op.guard, report, live=p.core.L,
                                wide=p.fused.q100.wide, check=check, prepare=prepare)
        p.need(report.get('certified') is True, 'refined domain did not certify')
        row['score_abs_bound'] = report['cube_upper']
        return s


def main():
    runtime.w135._FusedProxy = _CandidateProxy
    return runtime.worker_main(cases, guard, __file__, new_pins=NEW_PINS, plan=PLAN,
                               admission_sha=ADMISSION_SHA)


if __name__ == '__main__':
    raise SystemExit(main())
