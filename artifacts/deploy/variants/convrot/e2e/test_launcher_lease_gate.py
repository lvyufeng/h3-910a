"""Tests and mutation coverage for the launcher lease gate. Offline, no ssh, no device.

Every run in this family passes through launch_round43.live(), which decides
whether a ts-58 lease is admissible. A regression there would either block all
future runs or, worse, admit a lease for the wrong host, pool, case or time
window. No test currently exercises it directly, so this module does two things:

1. Behaviour tests against synthetic lease records. No real lease file is read,
   no network call is made, and no host is contacted.
2. Mutation coverage. Deliberate defects are injected into a copy of live() and
   the behaviour tests must catch each one. A surviving mutant would mean the
   lease gate could be weakened without any test failing.

The real launcher module is never modified.
"""
import datetime as dt
import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

HERE = Path(__file__).resolve().parent

# launch_round43 imports its siblings by bare name, so the e2e directory and its
# parent must be importable regardless of how this test module was loaded.
for _p in (str(HERE), str(HERE.parent)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import launch_round43 as launcher  # noqa: E402
import round43_cases as cases  # noqa: E402

KEY = 'c116'
MARGIN = 100  # seconds, as main() passes margin+30
SOURCE = (HERE / 'launch_round43.py').read_text()

LIVE_SRC = (
    "def live(margin,key):\n"
    "    l=json.loads((Path.home()/'.local/share/ts-fleet-bridge/leases.json').read_bytes())['ts-58'];"
    "a,b=map(dt.datetime.fromisoformat,(l['claimed_at'],l['expires_at']));"
    "now=dt.datetime.now(dt.timezone.utc)\n"
    "    old.need((l['host'],l['note'],l['pool'])==('ts-58','#30:'+cases.parent(key),'dormant') "
    "and b-a==dt.timedelta(minutes=40) and a<=now<b-dt.timedelta(seconds=margin),"
    "'insufficient time or wrong lease');return l\n"
)


def lease(**over):
    """A synthetic ts-58 lease record. Defaults are the only admissible shape."""
    now = dt.datetime.now(dt.timezone.utc)
    a = now - dt.timedelta(seconds=over.pop('age_s', 300))
    b = a + dt.timedelta(minutes=over.pop('ttl_min', 40))
    rec = dict(host='ts-58', note='#30:' + cases.parent(KEY), pool='dormant',
               claimed_at=a.isoformat(), expires_at=b.isoformat())
    rec.update(over)
    return rec

class LiveBehaviour(unittest.TestCase):
    """The admissible shape is narrow; everything else must be refused.

    ``LIVE`` is the callable under test. Mutation coverage rebinds it, so these
    tests must never read ``launcher.live`` directly.
    """

    LIVE = None  # a staticmethod, set at import time below

    def call(self, rec, margin=MARGIN, key=KEY, live=None, stored_under='ts-58'):
        # Must go through the class: a plain function stored as a class
        # attribute binds as a method on instance access, which would pass
        # self as a third argument to live(margin, key).
        live = live or type(self).LIVE
        payload = json.dumps({stored_under: rec}).encode()
        with patch.object(Path, 'home', return_value=Path('/nonexistent-home')), \
             patch.object(Path, 'read_bytes', lambda self: payload):
            try:
                live(margin, key)
                return None
            except Exception as exc:
                return f'{type(exc).__name__}'

    def test_a_correct_lease_is_admitted(self):
        self.assertIsNone(self.call(lease()))
        self.assertIsNone(self.call(lease(age_s=600)))
        # 35 minutes old still leaves room for a 100 s margin.
        self.assertIsNone(self.call(lease(age_s=35 * 60)))

    def test_the_lease_must_be_stored_under_the_ts_58_key(self):
        # The gate reads the 'ts-58' entry by name. A record filed under another
        # host must never be substituted for it, even when its own fields claim
        # to be a valid ts-58 lease.
        good = lease()
        for wrong_key in ('ts-134', 'ts-133', 'ts-58 ', 'TS-58', ''):
            with self.subTest(stored_under=wrong_key):
                self.assertEqual(self.call(good, stored_under=wrong_key), 'KeyError')
        # A ts-58 entry alongside a foreign one is still read from 'ts-58'.
        payload = json.dumps({'ts-134': dict(good, host='ts-134'), 'ts-58': good}).encode()
        with patch.object(Path, 'home', return_value=Path('/nonexistent-home')), \
             patch.object(Path, 'read_bytes', lambda self: payload):
            # live() returns the ts-58 record it read.
            self.assertEqual(type(self).LIVE(MARGIN, KEY), good)

    def test_wrong_host_pool_or_case_is_refused(self):
        for label, over in (('host', dict(host='ts-134')),
                            ('pool', dict(pool='owned')),
                            ('pool ci', dict(pool='ci')),
                            ('note', dict(note='#30:' + cases.parent('c121'))),
                            ('note other issue', dict(note='#25:e2e20261210c116'))):
            with self.subTest(label=label):
                self.assertEqual(self.call(lease(**over)), 'ValueError')

    def test_a_lease_that_is_not_exactly_forty_minutes_is_refused(self):
        for ttl in (20, 30, 39, 41, 60, 240):
            with self.subTest(ttl_min=ttl):
                self.assertEqual(self.call(lease(ttl_min=ttl)), 'ValueError')

    def test_an_expiring_lease_is_refused(self):
        # 39 minutes old leaves 60 s, below the 100 s margin.
        self.assertEqual(self.call(lease(age_s=39 * 60)), 'ValueError')
        # A larger margin must refuse an otherwise-admissible lease.
        self.assertEqual(self.call(lease(age_s=35 * 60), margin=400), 'ValueError')

    def test_a_lease_from_the_future_is_refused(self):
        self.assertEqual(self.call(lease(age_s=-600)), 'ValueError')

    def test_the_margin_is_honoured_not_ignored(self):
        rec = lease(age_s=35 * 60)  # 300 s remaining
        self.assertIsNone(self.call(rec, margin=100))
        self.assertEqual(self.call(rec, margin=400), 'ValueError')


LiveBehaviour.LIVE = staticmethod(launcher.live)


# (name, old fragment, new fragment) inside LIVE_SRC. Each must appear once.
MUTANTS = (
    ('host_unchecked', "(l['host'],l['note'],l['pool'])==('ts-58','#30:'+cases.parent(key),'dormant')",
     "(l['note'],l['pool'])==('#30:'+cases.parent(key),'dormant')"),
    ('pool_unchecked', "(l['host'],l['note'],l['pool'])==('ts-58','#30:'+cases.parent(key),'dormant')",
     "(l['host'],l['note'])==('ts-58','#30:'+cases.parent(key))"),
    ('note_unchecked', "(l['host'],l['note'],l['pool'])==('ts-58','#30:'+cases.parent(key),'dormant')",
     "(l['host'],l['pool'])==('ts-58','dormant')"),
    ('ttl_unchecked', " and b-a==dt.timedelta(minutes=40)", ""),
    ('ttl_widened', "b-a==dt.timedelta(minutes=40)", "b-a<=dt.timedelta(minutes=240)"),
    ('margin_dropped', " and a<=now<b-dt.timedelta(seconds=margin)", " and a<=now<b"),
    ('expiry_dropped', " and a<=now<b-dt.timedelta(seconds=margin)", " and a<=now"),
    ('start_dropped', " and a<=now<b-dt.timedelta(seconds=margin)", " and now<b-dt.timedelta(seconds=margin)"),
    ('margin_halved', "b-dt.timedelta(seconds=margin)", "b-dt.timedelta(seconds=margin//2)"),
    ('any_host_key', "['ts-58'];a,b", "['ts-58'] if 'ts-58' in json.loads((Path.home()/'.local/share/ts-fleet-bridge/leases.json').read_bytes()) else list(json.loads((Path.home()/'.local/share/ts-fleet-bridge/leases.json').read_bytes()).values())[0];a,b"),
)


class LiveIsProtected(unittest.TestCase):
    """Each deliberate defect in live() must be caught by LiveBehaviour."""

    def _load(self, name, old, new, tmp):
        if LIVE_SRC.count(old) != 1:
            return None
        mod_src = SOURCE.replace(LIVE_SRC, LIVE_SRC.replace(old, new))
        if mod_src == SOURCE:
            return None
        path = Path(tmp) / f'{name}.py'
        path.write_text(mod_src)
        spec = importlib.util.spec_from_file_location(name, path)
        mod = importlib.util.module_from_spec(spec)
        sys.path.insert(0, str(HERE))
        sys.path.insert(0, str(HERE.parent))
        spec.loader.exec_module(mod)
        return mod

    def test_every_mutant_is_caught(self):
        survivors = []
        tests = ('test_a_correct_lease_is_admitted',
                 'test_the_lease_must_be_stored_under_the_ts_58_key',
                 'test_wrong_host_pool_or_case_is_refused',
                 'test_a_lease_that_is_not_exactly_forty_minutes_is_refused',
                 'test_an_expiring_lease_is_refused',
                 'test_a_lease_from_the_future_is_refused',
                 'test_the_margin_is_honoured_not_ignored')
        with tempfile.TemporaryDirectory() as tmp:
            for name, old, new in MUTANTS:
                mod = self._load(name, old, new, tmp)
                if mod is None:
                    survivors.append(f'{name}: anchor not unique or no-op')
                    continue
                # Rebind the callable under test, then run the behaviour suite.
                original = LiveBehaviour.LIVE
                LiveBehaviour.LIVE = staticmethod(mod.live)
                try:
                    caught = False
                    for test_name in tests:
                        result = unittest.TestResult()
                        unittest.TestSuite([LiveBehaviour(test_name)]).run(result)
                        if result.failures or result.errors:
                            caught = True
                            break
                finally:
                    LiveBehaviour.LIVE = original
                if not caught:
                    survivors.append(f'{name}: no behaviour test failed')
        self.assertEqual(survivors, [], 'lease-gate mutants survived:\n  ' + '\n  '.join(survivors))

    def test_mutants_are_real_changes(self):
        for name, old, _new in MUTANTS:
            self.assertEqual(LIVE_SRC.count(old), 1, f'{name}: anchor count != 1')

    def test_the_real_launcher_is_untouched(self):
        self.assertEqual((HERE / 'launch_round43.py').read_text(), SOURCE)
        self.assertIn(LIVE_SRC, SOURCE)
        self.assertEqual(launcher.SSH[-1], 'ts-58')


if __name__ == '__main__':
    unittest.main()
