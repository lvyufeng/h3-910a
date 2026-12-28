"""C158: four-step lean with the C118 cache, both verified candidates and the float-status monitor.

C155 already runs C153 (drop the provably redundant scaled-Q finiteness check) and C154
(hand the packed payload to `_put` without the per-transfer host copy).  C158 adds the
approved overflow plan:

* the per-block q/k/v `isfinite().all()` guard (0.472 s per block) is replaced by the 910A
  float-status register (`torch_npu.npu_get_float_status` / `npu_clear_float_status`,
  0.286 ms per block, C156/C157): read at domain entry (covers everything since the last
  clear, i.e. the projections and the previous block's attention), then clear;
* once per step the attention input `q` is checked on the host by decoding its raw bit
  patterns as integers (C157b proved the device-side boolean reductions are unreliable on
  this card) and the run fails if that truth check finds non-finite words.

This is an observation run: the status flags are recorded per block and not enforced, so a
healthy run reports whether any legitimate operator raises an overflow flag.  All
substitutions live inside this worker only; no inherited source, kernel, weight or
configuration is modified, and every C140 equivalence and cache receipt assertion still
applies.
"""
from __future__ import annotations

import hashlib
import json
import time

if __package__:
    from . import c123_native_prefix as p, c158_cases as cases, c158_guard as guard
    from . import c141_lean_runtime as runtime
else:
    import c123_native_prefix as p
    import c158_cases as cases
    import c158_guard as guard
    import c141_lean_runtime as runtime

NEW_PINS = {'c141_lean_runtime.py': 'd3e80a4b8d3118463146d032050d79506a06a81bc11507f1911ab5d20a79c238', 'c158_guard.py': 'afc009363b2e15637d2b500ac500a33034fc32e31d62e96ba232ca0ab8cdf949', 'c158_cases.py': '51227a62b025b0aa9a00ad87fe9c1d14c1858331ea6d2e358116009eff800093', 'c158-admission.json': '5f1fff32c9c021c8af7a541984a2f7212a42cbcad6d48ed9594d9a127856d181'}
ADMISSION_SHA = '5f1fff32c9c021c8af7a541984a2f7212a42cbcad6d48ed9594d9a127856d181'
PLAN = json.loads('{"authorization":"user_approved_plan_1_float_status_monitor_2026-12-28","c140_reference":{"clip_sha256":"bca2354b5c949f766807cc25b60013a5c2615d03c47a","gate":"6754d35b7c5bc30aabd786a1511087e69f68c9c6b4a07fa74e0f044364923a6e","receipt":"d4a4c47ec90b8ab5b5c196da60894c4864321e00336f9dd5fa38b9227ffb58b6"},"cache":"c118_process_private_immutable_bytes_40_transient_blocks_without_per_transfer_copy","candidate_a":"c153_drop_redundant_scaled_q_finiteness_check","candidate_b":"c154_no_per_transfer_host_copy_in_bytes_cache","candidate_c":"c156_c157_float_status_register_instead_of_per_block_isfinite","equivalence":"four_step_transitions_walk_outputs_final_live_and_refined_sites_equal_pinned_C140","fallback":"host_side_bit_pattern_truth_check_once_per_step","model_hash":"e889202c41dafb67b10d67b97f0d8541508036a6090af23425a5c2615d03c47a","observation":"status_flags_recorded_per_block_not_enforced","production_admitted":false,"request_sha256":"868ff31c3f8a699d43aaa91e0f7199c651ec858538a4b0dad61c3c4c6b3cafb1","scope":"c158-four-step-lean-cache-float-status-monitor-observation","steps":4,"terminal_decode":"none"}\n')
CONSTANTS_END = 'CONSTANTS_END'
BLOCKS_PER_STEP = 50
MONITOR_FILE = 'monitor.json'


class _StatusMonitor:
    """910A float-status register plus one host-side bit-pattern truth check per step."""

    def __init__(self):
        self.calls = 0
        self.entry_reads = 0
        self.entry_flagged_blocks = []
        self.clears = 0
        self.host_checks = 0
        self.host_nonfinite_words = 0
        self.host_check_s = 0.0
        self.status_s = 0.0
        self._fs = None

    def _tensor(self, t):
        if self._fs is None:
            self._fs = t.zeros(8, device=t.device('npu:0'))
        return self._fs

    def read_flagged(self, t):
        import torch_npu
        start = time.perf_counter()
        fs = self._tensor(t)
        values = [int(v) for v in torch_npu.npu_get_float_status(fs).cpu().tolist()]
        self.status_s += time.perf_counter() - start
        self.entry_reads += 1
        flagged = any(v != 0 for v in values)
        if flagged:
            self.entry_flagged_blocks.append(self.calls)
        return flagged

    def clear(self, t):
        import torch_npu
        start = time.perf_counter()
        torch_npu.npu_clear_float_status(self._tensor(t))
        self.status_s += time.perf_counter() - start
        self.clears += 1

    def host_truth(self, x):
        """Decode the raw FP16 bit patterns on the host; integers cannot be sanitised.

        An FP16 word with an all-ones exponent is inf or NaN: as a signed int16 that is
        0x7C00..0x7FFF (positive) or -1024..-1 (negative).
        """
        import torch
        start = time.perf_counter()
        host = x.view(torch.int16).cpu()
        positive = (host >= 0x7C00) & (host <= 0x7FFF)
        negative = (host <= -1) & (host >= -1024)
        nonfinite = int(positive.sum()) + int(negative.sum())
        self.host_check_s += time.perf_counter() - start
        self.host_checks += 1
        return nonfinite

    def summary(self):
        return dict(domain_calls=self.calls, status_entry_reads=self.entry_reads,
                    status_clears=self.clears,
                    status_flagged_blocks=self.entry_flagged_blocks[:64],
                    status_flagged_block_count=len(self.entry_flagged_blocks),
                    status_total_s=round(self.status_s, 6),
                    host_bit_checks=self.host_checks,
                    host_nonfinite_words=self.host_nonfinite_words,
                    host_check_total_s=round(self.host_check_s, 6),
                    blocks_per_step=BLOCKS_PER_STEP)


MON = _StatusMonitor()


class _CandidateProxy(runtime.w135._FusedProxy):
    """C135 domain guard with the float-status monitor instead of the tensor finiteness checks."""

    def domain(self, op, q, k, v, n_pad, row):
        t = op.t
        p.need(n_pad == 2 and op.guard() and all(
            x.shape == p.core.raw.G.shape and x.device == t.device('npu:0')
            and x.dtype == t.float16 and x.is_contiguous() for x in (q, k, v)), 'wrong QKV')
        MON.calls += 1
        if (MON.calls - 1) % BLOCKS_PER_STEP == 0:
            words = MON.host_truth(q)
            MON.host_nonfinite_words += words
            p.need(words == 0, 'host bit-pattern truth check found non-finite words')
        MON.read_flagged(t)
        MON.clear(t)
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
        r['backend'] = ('private Python bytearray built once; payload handed to _put '
                        'without a per-transfer host copy')
        return r


def _dump_monitor():
    try:
        root = p.core.folder(cases.KEY)
        raw = (json.dumps(MON.summary(), allow_nan=False, sort_keys=True,
                          separators=(',', ':')) + '\n').encode()
        p.c.write_new(root / MONITOR_FILE, raw)
    except Exception:
        pass


def main():
    runtime.w135._FusedProxy = _CandidateProxy
    runtime.cache._Candidate = _NoCopyCandidate
    try:
        return runtime.worker_main(cases, guard, __file__, new_pins=NEW_PINS, plan=PLAN,
                                   admission_sha=ADMISSION_SHA)
    finally:
        _dump_monitor()


if __name__ == '__main__':
    raise SystemExit(main())
