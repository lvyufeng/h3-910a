"""C01 offline contract: synthetic bytes and simulated syscalls, never the real file."""
from contextlib import ExitStack, contextmanager
from datetime import datetime, timedelta, timezone
from hashlib import sha256
import importlib.util
import json
import os
from pathlib import Path
import stat
import struct
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

if __package__:
    from . import real_qkv_inputs as inputs
    from .test_real_qkv import build_safetensors
else:
    import real_qkv_inputs as inputs
    from test_real_qkv import build_safetensors

rq, slab = inputs.rq, inputs.slab
HAS_NUMPY = importlib.util.find_spec('numpy') is not None
M, K, N, PANEL = 2, 64, 32, 16  # two K planes, two N panels, two physical output tiles


def digest(buf):
    return sha256(buf).hexdigest()


def signed(x):
    return x - 256 if x >= 128 else x


class Fixture:
    def __init__(self):
        self.w = bytes((23*i + 19*(i//K) + i//17) & 255 for i in range(N*K))
        self.scale = struct.pack(f'<{N}f', *(0.125 * (n+1) for n in range(N)))
        self.x = bytes(((i*17 + i//K) % 255 - 127) & 255 for i in range(M*K))
        self.raw = build_safetensors([('before', 'U8', [3], b'abc'),
                                      (inputs.SCALE_NAME, 'F32', [N, 1], self.scale),
                                      ('between', 'U8', [5], b'12345'),
                                      (inputs.WEIGHT_NAME, 'I8', [N, K], self.w),
                                      ('after', 'U8', [4], b'done')])
        self.h, = struct.unpack_from('<Q', self.raw)
        self.scale_offset = 8 + self.h + 3
        self.weight_offset = self.scale_offset + len(self.scale) + 5
        self.reads = [(8, 0), (self.h, 8), (len(self.w), self.weight_offset),
                      (len(self.scale), self.scale_offset)]
        # Independent [M,N] Python signed-integer reference and physical ABI.
        self.words = [sum(signed(self.x[m*K+k]) * signed(self.w[n*K+k]) for k in range(K))
                      for m in range(M) for n in range(N)]
        self.logical = struct.pack(f'<{M*N}i', *self.words)
        self.physical = b''.join(struct.pack('<i', self.words[m*N+n]) for n0 in range(0,N,16)
                                 for m in range(M) for n in range(n0,n0+16))
        self.packed_x = bytes(self.x[m*K+k] for base in range(0,K,32) for m in range(M)
                              for k in range(base, base+32))
        self.packed_w = bytes(self.w[n*K+k] for p in range(0,N,PANEL) for base in range(0,K,32)
                              for n in range(p,p+PANEL) for k in range(base,base+32))
        self.facts = dict(weight_sha256=digest(self.w), weight_scale_sha256=digest(self.scale),
                          activation_sha256=digest(self.x), header_sha256=digest(self.raw[8:8+self.h]),
                          packed_weight_sha256=digest(self.packed_w), packed_activation_sha256=digest(self.packed_x),
                          measured_oracle_sha256=digest(self.logical))
        self.pins = dict(FILE_SIZE=len(self.raw), HEADER_SIZE=self.h, HEADER_SHA=self.facts['header_sha256'],
                         WEIGHT_SHAPE=(N,K), WEIGHT_BYTES=len(self.w), WEIGHT_SHA=digest(self.w),
                         SCALE_SHAPE=(N,1), SCALE_BYTES=len(self.scale), SCALE_SHA=digest(self.scale),
                         ACTIVATION_SHA=digest(self.x), ORACLE_SHA=digest(self.logical), OUTPUT_BYTES=len(self.logical),
                         WITNESSES=(self.words[0], self.words[N-1]), WORST_ABS=max(map(abs,self.words)))
        self.file = dict(st_dev=2, st_mode=stat.S_IFREG | 0o400, st_uid=0, st_gid=0, st_nlink=1,
                         st_ino=inputs.INODE, st_size=len(self.raw), st_mtime_ns=inputs.MTIME_MS*10**6+446123,
                         st_ctime_ns=1234567)
        self.entries, self.opened, self.closed, self.observed = [], [], [], []
        self.stats = {'initial': {}, 'opened': {}, 'after_fd': {}, 'after_path': {}}
        self.fd_stats = self.path_stats = 0
        self.moved_dir = False
        self.payload = self.raw

    def open(self, name, flags, *, dir_fd):
        # No delegation to a real OS open. Check the exact ancestor chain and all flags.
        dirs = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC
        file_flags = os.O_RDONLY | os.O_NONBLOCK | os.O_NOFOLLOW | os.O_CLOEXEC
        expected = [('/', None, dirs), ('home', 10, dirs), ('h3-weights', 11, dirs),
                    ('transformer.safetensors', 12, file_flags)]
        n = len(self.opened)
        if n >= len(expected) or expected[n] != (name, dir_fd, flags):
            raise AssertionError('unexpected path, access mode or directory descriptor')
        self.opened.append(10+n)
        return 10+n

    def fstat(self, fd):
        if fd in (11,12):
            return SimpleNamespace(st_mode=stat.S_IFDIR | 0o755, st_dev=1, st_ino=fd)
        if fd != 13:
            raise AssertionError('unexpected fstat')
        phase = 'opened' if self.fd_stats == 0 else 'after_fd'
        self.fd_stats += 1
        return SimpleNamespace(**(self.file | self.stats[phase]))

    def stat(self, name, *, dir_fd, follow_symlinks):
        if follow_symlinks:
            raise AssertionError('must lstat the named entry')
        if (name, dir_fd) in (('home',10), ('h3-weights',11)):
            return SimpleNamespace(st_mode=stat.S_IFDIR | 0o755, st_dev=1,
                                   st_ino=dir_fd + (2 if self.moved_dir else 1))
        if (name, dir_fd) != ('transformer.safetensors',12):
            raise AssertionError('unexpected stat path')
        phase = 'initial' if self.path_stats == 0 else 'after_path'
        self.path_stats += 1
        return SimpleNamespace(**(self.file | self.stats[phase]))

    def pread(self, fd, count, offset):
        if fd != 13 or (count, offset) not in self.reads:
            raise AssertionError('undeclared file range')
        self.observed.append((count,offset))
        return self.payload[offset:offset+count]

    @contextmanager
    def installed(self):
        with ExitStack() as ctx:
            self.opened.clear(); self.closed.clear(); self.observed.clear()
            self.fd_stats = self.path_stats = 0
            for module, values in ((inputs,self.pins),
                    (rq,dict(M=M, K=K, N=N, PANEL=PANEL, PANELS=N//PANEL)),
                    (slab,dict(M=M, K=K, N=N, PANEL=PANEL, PANELS=N//PANEL, K1=K//32, PANEL_BYTES=PANEL*K))):
                ctx.enter_context(patch.multiple(module, **values))
            ctx.enter_context(patch.object(inputs.socket, 'gethostname', return_value=inputs.HOST))
            ctx.enter_context(patch.object(rq, 'build_activation', return_value=self.x))
            # Replace just this module's OS namespace, not process-wide os calls used by imports.
            ctx.enter_context(patch.object(rq, 'os', SimpleNamespace(
                open=self.open, stat=self.stat, fstat=self.fstat, close=self.closed.append, pread=self.pread,
                O_RDONLY=os.O_RDONLY, O_DIRECTORY=os.O_DIRECTORY, O_NOFOLLOW=os.O_NOFOLLOW,
                O_CLOEXEC=os.O_CLOEXEC, O_NONBLOCK=os.O_NONBLOCK)))
            try:
                yield
            finally:
                if self.closed != self.opened[::-1]:
                    raise AssertionError('leaked checked-file descriptor')


class Inputs(unittest.TestCase):
    def test_pins_match_committed_audit_not_the_synthetic_b05_receipt(self):
        # Test-time provenance only; the deployed Python does not open repository data.
        r = json.loads(Path(__file__).with_name('ts58_realqkv_block0_audit_20261208.json').read_bytes())
        self.assertEqual((inputs.HOST, inputs.WEIGHTS_PATH, inputs.FILE_SIZE, inputs.INODE),
                         (r['host']['hostname'],r['weights_path'],r['weights_bytes'],r['weights_file']['inode']))
        timestamp = datetime.strptime(r['weights_file']['mtime_host'], '%Y-%m-%d %H:%M:%S.%f %z')
        self.assertEqual(inputs.MTIME_MS, (timestamp-datetime(1970,1,1,tzinfo=timezone.utc))//timedelta(milliseconds=1))
        self.assertEqual((inputs.HEADER_SIZE,inputs.HEADER_SHA, inputs.ACTIVATION_SHA,inputs.ORACLE_SHA,
                          inputs.WORST_ABS,inputs.WITNESSES,inputs.OUTPUT_BYTES),
                         (r['header_bytes'],r['header_sha256'],r['activation_sha256'],r['expected_i32_mn_sha256'],
                          r['worst_abs_accumulator'], tuple(r['witness_first_last']), r['blocked_bytes']))
        for name, shape, size, pin, key in (
            (inputs.WEIGHT_NAME,inputs.WEIGHT_SHAPE,inputs.WEIGHT_BYTES,inputs.WEIGHT_SHA,'qkv_weight'),
            (inputs.SCALE_NAME,inputs.SCALE_SHAPE,inputs.SCALE_BYTES,inputs.SCALE_SHA,'qkv_scale')):
            t = r[key]
            self.assertEqual((name,list(shape),size,pin), (t['name'],t['shape'],t['bytes'],t['sha256']))
        self.assertEqual((rq.M,rq.K,rq.N,slab.K1,slab.PANELS,slab.PANEL,slab.C0), (16,5376,21504,168,336,64,32))

    @unittest.skipUnless(HAS_NUMPY, 'numpy required for exact reference')
    def test_prepare_small_two_panel_oracle_payload_and_hashes(self):
        import numpy as np
        f = Fixture()
        with f.installed():
            operands, mn, facts = inputs.prepare()
            self.assertEqual(f.observed, f.reads)
            self.assertEqual((f.path_stats, f.fd_stats), (2,2))
            self.assertEqual(tuple(map(type, operands)), (bytearray,)*4)
            self.assertEqual(operands, (f.packed_x,f.packed_w,bytes([17])*32,bytes([237])*32))
            self.assertEqual(facts, f.facts)
            self.assertIsInstance(mn, np.ndarray)
            self.assertEqual((mn.shape, mn.dtype, mn.flags.writeable), ((M,N),np.int32,False))
            self.assertEqual(mn.tobytes(), f.logical)
            self.assertEqual(rq.blocked_mn(mn), f.physical)
            self.assertTrue(inputs.compare_output(f.physical, mn)['exact_accumulator_match'])

    def test_host_refusal_never_opens_a_path(self):
        f = Fixture()
        with f.installed(), patch.object(inputs.socket, 'gethostname', return_value='not-ascend58'):
            with self.assertRaisesRegex(rq.AuditError, 'wrong_weights_host'):
                inputs.prepare()
            self.assertEqual(f.opened, [])

    def test_initial_file_metadata_refuses_before_payload_open(self):
        for change in (dict(st_mode=stat.S_IFLNK|0o400),dict(st_mode=stat.S_IFIFO|0o400),
                       dict(st_mode=stat.S_IFREG|0o600),dict(st_mode=stat.S_IFREG|0o440),dict(st_uid=1),
                       dict(st_ino=inputs.INODE+1),dict(st_nlink=2),dict(st_size=8),dict(st_mtime_ns=17)):
            f = Fixture(); f.stats['initial'] = change
            with self.subTest(change=change), f.installed():
                with self.assertRaisesRegex(rq.AuditError, 'weights_(identity_changed|not_regular)'):
                    inputs.prepare()
                self.assertEqual((f.opened, f.observed), ([10,11,12], []))

    def test_fstat_path_and_directory_drift_do_not_release_inputs(self):
        for phase, field in (('opened','st_dev'), ('opened','st_ino'), ('opened','st_gid'),
                             ('after_fd','st_size'), ('after_fd','st_nlink'), ('after_fd','st_mode'),
                             ('after_fd','st_mtime_ns'), ('after_path','st_ctime_ns'), ('after_path','st_ino')):
            f = Fixture(); f.stats[phase][field] = f.file[field]+1
            with self.subTest(phase=phase, field=field), f.installed():
                with self.assertRaisesRegex(rq.AuditError, 'weights_changed'):
                    inputs.prepare()
                self.assertEqual(f.observed, [] if phase == 'opened' else f.reads)
        f = Fixture(); f.moved_dir = True
        with f.installed(), self.assertRaisesRegex(rq.AuditError, 'weights_directory_changed'):
            inputs.prepare()

    def test_bounded_reads_fail_closed_on_each_pin(self):
        for name, bad, code, count in (
            ('HEADER_SIZE', 8, 'header_length_changed', 1), ('HEADER_SHA', '0'*64, 'header_hash_changed', 2),
            ('WEIGHT_NAME', 'similar.weight', 'block0_tensor_name_changed', 2),
            ('SCALE_NAME', 'almost.weight_scale', 'block0_tensor_name_changed', 2),
            ('WEIGHT_SHAPE', (K,N), 'block0_tensor_changed', 2), ('SCALE_SHAPE', (1,N), 'block0_tensor_changed', 2),
            ('WEIGHT_BYTES', N*K-1, 'block0_tensor_changed', 2), ('SCALE_BYTES', N*4-1, 'block0_tensor_changed', 2),
            ('WEIGHT_SHA', '0'*64, 'weight_hash_changed', 3), ('SCALE_SHA', '0'*64, 'weight_scale_hash_changed', 4),
            ('ACTIVATION_SHA', '0'*64, 'activation_changed', 4)):
            f = Fixture()
            with self.subTest(pin=name), f.installed(), patch.object(inputs, name, bad):
                with self.assertRaisesRegex(rq.AuditError, code):
                    inputs.prepare()
                self.assertEqual(f.observed, f.reads[:count])

    def test_missing_short_payload_and_no_numpy(self):
        f = Fixture()
        with f.installed(), patch.object(rq.os, 'open', side_effect=FileNotFoundError), \
             self.assertRaisesRegex(rq.AuditError, 'weights_io_failed'):
            inputs.prepare()
        for length, err in ((4,'header_truncated'),(8,'short_read'),(f.weight_offset,'short_read')):
            f.payload = f.raw[:length]
            with self.subTest(length=length), f.installed(), self.assertRaisesRegex(rq.AuditError, err):
                inputs.prepare()
        f.payload = f.raw
        with f.installed(), patch.dict(sys.modules, numpy=None), \
             self.assertRaisesRegex(rq.AuditError, 'numpy_required_for_reference'):
            inputs.prepare()

    @unittest.skipUnless(HAS_NUMPY, 'numpy required for exact reference')
    def test_wrong_oracle_or_incomplete_panel_fails_closed(self):
        f = Fixture()
        for name, value, err in (('ORACLE_SHA','0'*64,'oracle_changed'),('WITNESSES',(0,0),'oracle_changed'),
                                 ('WORST_ABS',0,'oracle_changed'),('OUTPUT_BYTES',4,'oracle_shape_changed')):
            with self.subTest(name=name), f.installed(), patch.object(inputs,name,value), \
                 self.assertRaisesRegex(rq.AuditError, err):
                inputs.prepare()
        for panels, err in (([(1,bytes(PANEL*K))], 'weight_panel_extent'), ([], 'packed_operand_extent')):
            with self.subTest(err=err), f.installed(), patch.object(slab,'iter_weight_panels',return_value=panels), \
                 self.assertRaisesRegex(rq.AuditError, err):
                inputs.prepare()

    def test_compare_full_words_real_coordinates_and_no_numpy(self):
        # Only the two public witness numbers are real; all other words are synthetic.
        words = list(range(M*N)); words[0], words[N-1] = inputs.WITNESSES
        words[N] = -2**31
        logical = struct.pack(f'<{M*N}i', *words)
        expected = memoryview(logical).cast('i', (M,N))
        def physical(vals):
            return b''.join(struct.pack('<i', vals[m*N+n]) for base in (0,16)
                            for m in range(M) for n in range(base,base+16))
        with patch.multiple(rq, M=M,N=N), patch.object(inputs,'ORACLE_SHA',digest(logical)), patch.dict(sys.modules,numpy=None):
            self.assertEqual(inputs.compare_output(physical(words), expected), {
                'words': M*N, 'mismatching_i32_words': 0, 'max_abs_i32_difference': 0,
                'got_i32_mn_sha256': digest(logical), 'expected_i32_mn_sha256': digest(logical),
                'witness_first_i32': 138414, 'witness_last_i32': 180631, 'witness_match': True,
                'exact_accumulator_match': True})
            words[N] = 2**31-1
            bad = inputs.compare_output(physical(words), expected)
            self.assertEqual((bad['mismatching_i32_words'],bad['max_abs_i32_difference'],bad['exact_accumulator_match'],
                              bad['witness_match']), (1,2**32-1,False,True))
            words[N-1] = 0
            bad = inputs.compare_output(physical(words), expected)
            self.assertEqual((bad['mismatching_i32_words'],bad['witness_last_i32'],bad['witness_match']), (2,0,False))
            for raw in (logical[:-1],logical+b'!',memoryview(logical+logical)[::2],None):
                with self.subTest(raw_type=type(raw)), self.assertRaisesRegex(rq.AuditError,'blocked_readback_size'):
                    inputs.compare_output(raw, expected)
            for wrong in (logical,expected.cast('B').cast('I',(M,N)),expected.cast('B').cast('i',(N,M))):
                with self.assertRaisesRegex(rq.AuditError,'expected_i32_mn_layout'):
                    inputs.compare_output(physical(words),wrong)
            with patch.object(inputs,'ORACLE_SHA','0'*64), self.assertRaisesRegex(rq.AuditError,'oracle_changed'):
                inputs.compare_output(physical(words),expected)


if __name__ == '__main__':
    unittest.main()
