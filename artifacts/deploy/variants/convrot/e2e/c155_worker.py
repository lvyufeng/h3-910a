"""C155: four-step lean with the C118 cache and both device-verified candidates.

Two candidates were verified on device and change no numeric result:

* C153 -- drop the provably redundant scaled-Q finiteness check in the C135 domain guard
  (SCALE = 1/sqrt(128), so |s| <= 65504 * 0.0884 = 5790 < 65504 for finite q).  Measured
  -6.2 s per warm step.
* C154 -- hand the packed payload to `_put` without the per-transfer host copy
  (`immutable_pack_cache._BytesCache.transfer` used to do `temp = bytearray(payload)`
  before every `_put` because `torch.frombuffer` wants a writable buffer).  Measured
  -8.354 s per step with device content identical on all four I8 spans.

Both are applied here as runtime substitutions inside this worker only, so no inherited
source, kernel, weight or configuration is modified.  The run is the same four-step lean
forward as C141/C142 with the host pack cache enabled, so every walk output, step
transition, final live row and refined site is compared with the pinned C140 reference.
"""
from __future__ import annotations

import hashlib
import json
import time

if __package__:
    from . import c123_native_prefix as p, c155_cases as cases, c155_guard as guard
    from . import c141_lean_runtime as runtime
else:
    import c123_native_prefix as p
    import c155_cases as cases
    import c155_guard as guard
    import c141_lean_runtime as runtime

NEW_PINS = {'c141_lean_runtime.py': 'd3e80a4b8d3118463146d032050d79506a06a81bc11507f1911ab5d20a79c238', 'c155_guard.py': '3fa7fe54ae1a2f1ff6ab93970034ebdb57303add3f9a805a4ce50038304f2bfb', 'c155_cases.py': '61aedd82fc7becdb3dcd65a2c7c626c75329005f628147874e54b7dd65122a7b', 'c155-admission.json': 'eb1849f1c56cc70e3a5faf2200e9bd988edb6f98b207e14d23e087fd04d8c170'}
ADMISSION_SHA = 'eb1849f1c56cc70e3a5faf2200e9bd988edb6f98b207e14d23e087fd04d8c170'
PLAN = json.loads('{"authorization":"user_authorized_all_pinned_path_levers_2026-12-27","c140_reference":{"clip_sha256":"bca2354b5c949f766807cc25b60013a9fde4c2a8f85494d18521f68faa1f7165","gate":"6754d35b7c5bc30aabd786a1511087e69f68c9c6b4a07fa74e0f044364923a6e","receipt":"d4a4c47ec90b8ab5b5c196da60894c4864321e00336f9dd5fa38b9227ffb58b6"},"cache":"c118_process_private_immutable_bytes_40_transient_blocks_without_per_transfer_copy","candidate_a":"c153_drop_redundant_scaled_q_finiteness_check","candidate_b":"c154_no_per_transfer_host_copy_in_bytes_cache","equivalence":"four_step_transitions_walk_outputs_final_live_and_refined_sites_equal_pinned_C140","model_hash":"e889202c41dafb67b10d67b97f0d8541508036a6090af23425a5c2615d03c47a","production_admitted":false,"request_sha256":"868ff31c3f8a699d43aaa91e0f7199c651ec858538a4b0dad61c3c4c6b3cafb1","scope":"c155-four-step-lean-cache-with-both-verified-candidates","steps":4,"terminal_decode":"none"}\n')
CONSTANTS_END = 'CONSTANTS_END'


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


class _NoCopyCache(runtime.cache._BytesCache):
    """C118 bytes cache whose payload is a buffer built once and never copied per transfer."""

    def _build(self, shape, reader):
        base = runtime.cache.base
        n, k = shape
        size = n * k
        base._need(type(n) is int and type(k) is int and 0 < size <= self.budget - self.bytes,
                   'cache hard cap')
        raw = reader()
        base._need(len(raw) == size, 'source span size')
        hs = hashlib.sha256(raw).hexdigest()
        packed = runtime.cache.ls.bp.pack_static_weight(raw, n, k)
        del raw
        base._need(len(packed) == size, 'packed extent')
        hp = hashlib.sha256(packed).hexdigest()
        buffer = bytearray(packed)
        del packed
        base._need(type(buffer) is bytearray
                   and hashlib.sha256(buffer).hexdigest() == hp,
                   'buffered publication digest')
        self.identity()
        return runtime.cache._Entry(size, hs, hp, buffer)

    def transfer(self, key, shape, reader, put):
        base = runtime.cache.base
        base._need(not self.closed, 'closed host cache')
        fresh = key not in self.entries
        try:
            self.identity()
            if fresh:
                start = time.perf_counter()
                ent = self._build(shape, reader)
                self.build_s += time.perf_counter() - start
            else:
                ent = self.entries[key]
                base._need(type(ent.payload) is bytearray
                           and ent.size == len(ent.payload) == shape[0] * shape[1],
                           'cache geometry')
            self.identity()
            start = time.perf_counter()
            put(ent.payload)
            self.slot_copy_s += time.perf_counter() - start
            self.temporary_copy_bytes += ent.size
            self.identity()
            if fresh:
                self.entries[key] = ent
                self.bytes += ent.size
                self.misses += 1
            else:
                self.hits += 1
                self.hit_bytes += ent.size
        except BaseException:
            self.close()
            raise


class _NoCopyCandidate(runtime.cache._Candidate):
    """C118 candidate whose cache hands `_put` the payload without a per-transfer copy."""

    def __init__(self, st, plan, authorize):
        super().__init__(st, plan, authorize)
        self.cache.close()
        self.cache = _NoCopyCache(plan['worker_payload_cap'], self._source_identity)

    def receipt(self):
        r = super().receipt()
        r.update(backend='private Python bytearray built once; payload handed to _put '
                         'without a per-transfer host copy',
                 temporary_copy_bytes=self.cache.temporary_copy_bytes,
                 cold_pack_freeze_verify_s=r.pop('cold_pack_and_seal_s'),
                 temp_copy_and_h2d_sync_s=r.pop('mapped_copy_and_sync_s'))
        return r


def main():
    runtime.w135._FusedProxy = _CandidateProxy
    runtime.cache._Candidate = _NoCopyCandidate
    return runtime.worker_main(cases, guard, __file__, new_pins=NEW_PINS, plan=PLAN,
                               admission_sha=ADMISSION_SHA)


if __name__ == '__main__':
    raise SystemExit(main())
