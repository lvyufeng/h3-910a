"""Offline registration and lineage checks for C140 (long-lease full clip)."""
import datetime as dt
import hashlib
import json
from pathlib import Path
import unittest

if __package__:
    from . import c140_cases as case, c140_guard as guard, c140_launch_plan as plan
    from . import c140_worker as worker, c135_cases as c135case
    from . import c135_launch_plan as c135plan, round43_cases as registry
    from . import c124_readonly_site as site, decode_av_c140 as dec
else:
    import c140_cases as case
    import c140_guard as guard
    import c140_launch_plan as plan
    import c140_worker as worker
    import c135_cases as c135case
    import c135_launch_plan as c135plan
    import round43_cases as registry
    import c124_readonly_site as site
    import decode_av_c140 as dec

HERE = Path(__file__).resolve().parent


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def pin_path(name):
    if name == 'vae_decode_r124.py':
        return HERE.parents[3] / 'diagnostics/round124/NPU_vae_before124.py'
    return HERE / name


def wire(x):
    return (json.dumps(x, allow_nan=False, sort_keys=True, separators=(',', ':')) + '\n').encode()


class Registration(unittest.TestCase):
    def test_manifest_is_c135_closure_plus_ten_files(self):
        inherited = tuple(registry.files('c124'))
        c135_manifest = c135case.manifest()
        manifest = case.manifest()
        self.assertEqual(len(inherited), 93)
        self.assertEqual(len(c135_manifest), 98)
        self.assertEqual(len(manifest), 108)
        self.assertEqual(set(manifest) - set(c135_manifest), set(case.NEW_FILES))
        self.assertEqual(set(manifest) - set(case.NEW_FILES), set(c135_manifest))
        self.assertEqual(len(set(manifest) - set(case.NEW_FILES)), 98)
        self.assertEqual(case.RUN, 'e2e20261210c140')
        self.assertEqual(case.SCOPE, 'convrot_ts58_card0_c140')
        self.assertEqual((case.SECONDS, case.MARGIN, case.ENTRY, case.LEASE_MINUTES),
                         (23400, 23550, 'c140_worker', 480))
        self.assertTrue(case.comment().isdecimal() and int(case.comment()) > 0)
        self.assertNotEqual(case.comment(), 'PENDING_COMMENT')
        self.assertEqual(case.parent(), case.RUN)

    def test_worker_self_pin_is_the_only_unpinned_new_file(self):
        self.assertEqual(set(case.NEW_FILES) - set(worker.NEW_PINS), {'c140_worker.py'})
        self.assertEqual(len(worker.NEW_PINS), 9)
        for name, pin in worker.NEW_PINS.items():
            self.assertEqual(len(pin), 64)
            self.assertRegex(pin, '^[0-9a-f]{64}$')
            self.assertEqual(sha(pin_path(name)), pin, name)
        self.assertEqual(worker.ADMISSION_SHA, worker.NEW_PINS['c140-admission.json'])
        self.assertEqual(worker.ADMISSION_SHA, plan.PINS['c140-admission.json'])
        for name in case.NEW_FILES:
            self.assertEqual(plan.PINS[name], sha(pin_path(name)), name)

    def test_controller_plan_locks_the_complete_108_file_manifest(self):
        sources, metadata, env = plan.prepare(registry, HERE)
        self.assertEqual(len(sources), 108)
        self.assertEqual(set(sources), set(case.manifest()))
        self.assertEqual(len(metadata), 13)
        self.assertEqual(metadata - {'c140-admission.json'},
                         {n for n in c135case.manifest() if n.endswith('.json')})
        for name, pin in plan.PINS.items():
            self.assertEqual(sha(pin_path(name)), pin, name)
            self.assertEqual(sources[name], pin, name)
        self.assertEqual(sources['decode_av_c140.py'], worker.NEW_PINS['decode_av_c140.py'])
        self.assertEqual(sources['audio_fp32_route_c140.py'], worker.NEW_PINS['audio_fp32_route_c140.py'])
        self.assertEqual(sources['c111_audio_wide.py'], worker.NEW_PINS['c111_audio_wide.py'])
        self.assertEqual(sources['c106_audio_decoder.py'], worker.NEW_PINS['c106_audio_decoder.py'])
        self.assertEqual(sources['decode_av.py'], worker.NEW_PINS['decode_av.py'])
        self.assertEqual(sources['vae_decode_r124.py'], worker.NEW_PINS['vae_decode_r124.py'])
        self.assertIn('VLLM_OMNI_910A_TE_DTYPE=fp16', env)
        self.assertIn('H3_C96_RECEIPT_SHA256=', env)
        self.assertEqual(sources['fa910a.py'],
                         '937671efa50e20ce57c94477946d89e69b6c5e82d905ba41e5d5a203508853f1')
        self.assertEqual(sources['component-identities-323.json'],
                         '12056b003d5c8960faa869ba6f7cacecaa3ff02e3f68b3bc12b51c43b6f5a221')

    def test_admission_bytes_are_exactly_the_worker_plan(self):
        raw = (HERE / 'c140-admission.json').read_bytes()
        self.assertEqual(raw, wire(worker.PLAN))
        self.assertEqual(worker.ADMISSION_SHA, hashlib.sha256(raw).hexdigest())
        self.assertEqual(worker.PLAN['scope'],
                         'c140-single-card-full-50-step-generation-and-native-av-decode')
        self.assertEqual((worker.PLAN['steps'], worker.PLAN['replay_steps'],
                          worker.PLAN['novel_backend']),
                         (50, 4, 'sealed-C109-all-50'))
        self.assertEqual(worker.PLAN['terminal_decode'],
                         'decode_av_private_native_decode_v1_h264_aac')
        self.assertEqual(worker.PLAN['audio_convolution'],
                         'c111_c115_exact_fp32_convolution_routing')
        self.assertEqual(worker.PLAN['certificate'],
                         'c134_refined_partition_of_c92_16384')
        self.assertEqual(worker.PLAN['request_sha256'], site.REQUEST)
        self.assertEqual(worker.PLAN['model_hash'], site.MODEL)
        self.assertEqual(worker.PLAN['c135_original']['walks'],
                         list(worker.C135_WALKS))
        self.assertEqual(worker.PLAN['c135_original']['steps'],
                         list(worker.C135_STEPS))

    def test_c135_and_c123_originals_match_the_recorded_readbacks(self):
        self.assertEqual(sha(HERE / 'c135_readback_20261217/execution-gate.json'),
                         worker.C135_GATE)
        self.assertEqual(sha(HERE / 'c135_readback_20261217/walk-0.json'),
                         worker.C135_WALKS[0])
        self.assertEqual(sha(HERE / 'c135_readback_20261217/complete-step-0.json'),
                         worker.C135_STEPS[0])
        self.assertEqual(sha(HERE / 'c135_readback_20261217/walk-2.json'),
                         '45db24dc2e4c13416375478b8b728e7eee204f7172c16d617766a8712d792f44')
        self.assertEqual(sha(HERE / 'c135_readback_20261217/complete-step-3.json'),
                         '1ba00f4328f1a819cacd2085528e79dc374ad9c3f8d79ed4c5a15aa3e525e382')
        self.assertEqual(worker.C135_WORKER, 'bd38ce282a141e40eb4fb2720a616387dc5c837ea2722e57a779aad4302172af')
        self.assertEqual(worker.C135_WORKER, sha(HERE / 'c135_worker.py'))
        self.assertEqual(worker.C135_CASES, sha(HERE / 'c135_cases.py'))
        self.assertEqual(worker.C135_GUARD, sha(HERE / 'c135_guard.py'))
        self.assertEqual(worker.C135_ADMISSION, sha(HERE / 'c135-admission.json'))
        self.assertEqual(worker.C135_ADMISSION, c135plan.PINS['c135-admission.json'])
        self.assertEqual(worker.PLAN['c123_original']['walks'], list(site.OLD_WALKS))
        self.assertEqual(worker.PLAN['c123_original']['gate'], site.OLD_GATE)
        self.assertEqual(worker.PLAN['c123_original']['receipt'], site.OLD_RECEIPT)

    def test_fa_prerequisites_match_the_audited_c58_c64_object(self):
        self.assertEqual(worker.FA_STEM, 'b1_h32_n1920_d64_br128_bc240_c32_k1797_v3')
        self.assertEqual(worker.FA_KNOWN_OBJ,
                         '13969fa67d3738217478e1ef12e3e33871ef555b0decb3295a6fe5fa4ceb335f')
        self.assertEqual(worker.FA_KNOWN_META,
                         '22f70fe265fcadf7a72860442e2ec4bcdfdfaf414dcef21e83de1998d3d0cfcd')
        r58 = json.loads((HERE / 'ts58_c58_20261210.json').read_bytes())
        built = r58['built_artifact']
        self.assertEqual((built['object_sha256'], built['metadata_sha256'],
                          built['cache_key'], built['block_dim']),
                         (worker.FA_KNOWN_OBJ, worker.FA_KNOWN_META, worker.FA_STEM, 32))
        self.assertEqual((worker.FA_ALLOC, worker.FA_ROWS, worker.FA_HEADS, worker.FA_DIM),
                         (1920, 1797, 32, 64))

    def test_guard_accepts_480_minutes_and_rejects_240_minutes(self):
        now = dt.datetime(2026, 12, 23, 6, 0, tzinfo=dt.timezone.utc)
        claimed = now
        sources = {n: 'a' * 64 for n in case.manifest()}
        clock = dict(controller_verified_at=now.isoformat(), target_boot_id='0' * 8 + '-0000-0000-0000-' + '0' * 12,
                     target_boottime_ns=1_000_000_000)
        value = dict(scope=case.SCOPE, run_id=case.RUN,
                     start_comment='https://github.com/lvyufeng/h3-910a/issues/30#issuecomment-' + case.comment(),
                     project_in_progress_verified=True,
                     lease=dict(host='ts-58', pool='dormant', note='#30:' + case.RUN,
                                claimed_at=claimed.isoformat(),
                                expires_at=(claimed + dt.timedelta(minutes=480)).isoformat()),
                     clock=clock, sources=sources, cann_env_sha256=guard.CANN,
                     bridge_sha256=guard.c.BRIDGE_SHA)
        got = guard._handoff(value, boot_id=clock['target_boot_id'], now_ns=5_000_000_000,
                             source_hashes=sources, scope=case.SCOPE, run_id=case.RUN,
                             sources=tuple(sources))
        self.assertEqual(got['handoff_age_ns'], 4_000_000_000)
        bad = json.loads(json.dumps(value))
        bad['lease']['expires_at'] = (claimed + dt.timedelta(minutes=240)).isoformat()
        with self.assertRaises(guard.c.Stop) as ctx:
            guard._handoff(bad, boot_id=clock['target_boot_id'], now_ns=5_000_000_000,
                           source_hashes=sources, scope=case.SCOPE, run_id=case.RUN,
                           sources=tuple(sources))
        self.assertEqual(str(ctx.exception), 'inactive_or_wrong_ttl')

    def test_guard_module_binds_c140_constants(self):
        self.assertEqual(guard.cases, case)
        self.assertEqual(guard.CANN, 'bbbda1c0f925b0e8673e8c83958d6bb333e0e7d3ed0eb389db1457d92b3c3b12')
        self.assertEqual(Path(guard.__file__).name, 'c140_guard.py')
        self.assertEqual(worker.ROOT, Path('/home/h3-convrot-i8-e2e20261210c140'))
        self.assertEqual(worker.LIMIT, 23400)
        self.assertEqual(worker.MARGIN, 23550)

    def test_controller_literals_match_the_guard_pins(self):
        text = (HERE / 'c140_launch.py').read_text()
        self.assertIn("cann_env_sha256='bbbda1c0f925b0e8673e8c83958d6bb333e0e7d3ed0eb389db1457d92b3c3b12'", text)
        self.assertIn("bridge_sha256='bd50d7005bf48e9a9a853c01750eaea4eefbb3e0f69abb2e7153aa7139e8b043'", text)
        self.assertIn("timeout=case.SECONDS + 50", text)
        self.assertIn("len(manifest) == len(sources) == 108", text)
        self.assertEqual(guard.CANN, 'bbbda1c0f925b0e8673e8c83958d6bb333e0e7d3ed0eb389db1457d92b3c3b12')
        self.assertEqual(worker.C135_GATE, '89d3d6a3636813d45747a6b8ac689086b1c3e0c38284f9846c07290069e59c15')

    def test_post_loop_fixes_and_historical_decode_cann_pin_are_locked(self):
        text = (HERE / 'c140_worker.py').read_text()
        self.assertNotIn('p.ls._sha(', text)
        self.assertIn("p.ref.fp32_receipt(t, video_rows)['sha256']", text)
        self.assertIn("r['store_exit_s'] = time.monotonic() - start\n"
                      "    r['store_closed'] = st._plan.closed and not st._slots and not st._regs", text)
        self.assertNotIn('store_closed = st._plan.closed', text)
        self.assertIn('decode_cann_pin_correction', text)
        self.assertIn('DECODE_CANN_HISTORICAL', text)
        self.assertEqual(len(worker.DECODE_CANN_HISTORICAL), 62)
        self.assertEqual(len(worker.DECODE_CANN_FULL), 64)
        self.assertEqual(worker.DECODE_CANN_HISTORICAL, dec.CANN_SHA)
        self.assertEqual(worker.DECODE_CANN_FULL, guard.CANN)
        self.assertEqual(worker.DECODE_CANN_FULL, 'bbbda1c0f925b0e8673e8c83958d6bb333e0e7d3ed0eb389db1457d92b3c3b12')
        self.assertEqual(sha(pin_path('decode_av.py')),
                         '347ff6062bbb848d9244fe8f257c76b622b4a3bf9b3aa6008d48b27b69612053')
        self.assertEqual(sha(pin_path('decode_av_c140.py')), worker.NEW_PINS['decode_av_c140.py'])
        self.assertEqual(sha(pin_path('decode_av_c140.py')), plan.PINS['decode_av_c140.py'])
        self.assertIn("dec.CANN_SHA = measured_cann", text)
        self.assertIn("dec.CANN_SHA = old_dec_pin", text)
        old = (HERE / 'decode_av.py').read_text()
        cur = (HERE / 'decode_av_c140.py').read_text()
        helper = (HERE / 'audio_fp32_route_c140.py').read_text()
        self.assertEqual(old.count('trust_remote_code=True).eval()'), 0)
        self.assertEqual(cur.count('trust_remote_code=True).eval()'), 2)
        self.assertIn('import decode_av_c140 as dec', text)
        self.assertIn('import audio_fp32_route_c140 as aroute', text)
        self.assertIn('r111 = aroute.import_route()', text)
        self.assertIn('route_modules = (aroute, r111, r111.base, r111.fixed, r111.limb, r111.av)', text)
        self.assertIn('audio_conv_routing=audio_conv_routing', cur)
        self.assertIn('audio_conv_routing=routing', cur)
        self.assertIn('audio_route.exact_audio_routing', cur)
        self.assertNotIn('set_option', cur)
        self.assertNotIn('set_option', helper)
        self.assertIn('allow_fp32_to_fp16 is not enabled', cur)
        self.assertIn('use_deterministic_algorithms(True, warn_only=False)', helper)
        self.assertIn("ledger.get('depthwise') == 254", helper)

    def test_exact_fp32_audio_routing_closure_matches_the_private_pins(self):
        got = dec.audio_route.source_sha256()
        sources, _, _ = plan.prepare(registry, HERE)
        self.assertEqual(got, {n: sources[n] for n in got})
        self.assertEqual(set(got), {'audio_fp32_route_c140.py', 'c111_audio_wide.py',
                                    'c106_audio_decoder.py', 'c102_deterministic_pair.py',
                                    'c96_real_input.py', 'decode_av.py'})
        for name in ('c111_audio_wide.py', 'c106_audio_decoder.py',
                     'c102_deterministic_pair.py', 'c96_real_input.py'):
            self.assertIn(name, set(registry.files('c124')) | set(case.NEW_FILES))


    def test_saved_is_passed_into_measure_and_no_implicit_globals_remain(self):
        import ast
        import builtins
        import symtable
        source = (HERE / 'c140_worker.py').read_text()
        top = symtable.symtable(source, 'c140_worker.py', 'exec')
        allowed = (set(top.get_identifiers()) | set(dir(builtins))
                   | {'__file__', '__name__', '__doc__', '__package__'})
        unresolved = []

        def walk(table):
            for symbol in table.get_symbols():
                if (symbol.is_referenced() and symbol.is_global()
                        and not symbol.is_assigned()
                        and symbol.get_name() not in allowed):
                    unresolved.append((table.get_name(), symbol.get_name()))
            for child in table.get_children():
                walk(child)

        walk(top)
        self.assertEqual(unresolved, [])
        tree = ast.parse(source)
        measures = [n for n in ast.walk(tree)
                    if isinstance(n, ast.FunctionDef) and n.name == 'measure']
        self.assertEqual(len(measures), 1)
        args = [a.arg for a in measures[0].args.args]
        self.assertEqual(args[:10],
                         ['t', 'npu', 'lib', 'auth', 'ctrl', 'h', 'r', 'save',
                          'saved', 'deadline'])
        calls = [n for n in ast.walk(tree)
                 if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)
                 and n.func.id == 'measure']
        self.assertTrue(any(isinstance(a, ast.Name) and a.id == 'saved'
                            for call in calls for a in call.args))
        self.assertIn('verify_steps(saved, r, walks135, steps135)', source)


if __name__ == '__main__':
    unittest.main()
