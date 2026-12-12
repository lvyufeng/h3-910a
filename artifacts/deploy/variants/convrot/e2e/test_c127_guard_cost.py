"""C127 stdlib-only regression tests; tampering stays entirely in memory."""
from copy import deepcopy
from pathlib import Path
import unittest
from unittest.mock import patch

if __package__:
    from . import c127_guard_cost as cost
else:
    import c127_guard_cost as cost


class GuardCost(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.receipt, cls.walks = cost.load()
        cls.report = cost.summary()

    def test_real_prefix_and_single_tiled_refusal(self):
        recorded = self.report['recorded']
        self.assertEqual((recorded['updates'], recorded['completed_layers'], recorded['primary_sites']),
                         (2, 149, 150))
        self.assertEqual(recorded['terminal_methods'],
                         {'global': 141, 'per_head_channel': 8, 'per_head_channel_and_tiles': 1})
        self.assertEqual(recorded['refused'], dict(step=2, layer=49, head=11, q_tile=8, k_tile=7,
                                                  examined_heads=12, upper=17785.81717553994, limit=16384))
        steps = recorded['steps']
        self.assertEqual([s['global_sites'] for s in steps], [47, 47, 47])
        self.assertEqual([s['refinement_layers']['per_head_channel'] for s in steps],
                         [[45, 48, 49], [45, 48, 49], [45, 48]])
        self.assertEqual([s['refinement_layers']['per_head_channel_and_tiles'] for s in steps],
                         [[], [], [49]])

    def test_no_c121_quarantine_or_replayed_poison_launch(self):
        steps = self.report['recorded']['steps']
        self.assertEqual([(s['clean_c79'], s['clean_c109'], s['dense'], s['poison_pairs']) for s in steps],
                         [(45, 0, 5, 0), (37, 13, 0, 0), (0, 49, 0, 49)])
        x = self.report['derived']
        self.assertEqual((x['clean_c79'], x['clean_c109'], x['dense'], x['poison_c109'], x['quarantined_c79']),
                         (82, 62, 5, 49, 0))
        self.assertEqual(x['poison_terminal_methods'], {'global': 47, 'per_head_channel': 2})
        self.assertEqual(x['all_terminal_methods'],
                         {'global': 188, 'per_head_channel': 10, 'per_head_channel_and_tiles': 1})

    def test_no_live_only_or_full_tensor_substitution_for_head_rechecks(self):
        x = self.report['derived']
        self.assertEqual(x['raw_call'], dict(o_shape=[1, 56, 12992, 128], calls=193, o_checks=193,
                                             half_per_check=93126656, half_element_visits=17973444608))
        self.assertEqual(x['whole_stats'], dict(o_shape=[12992, 128], calls=111, o_checks=6216,
                                                half_per_check=1662976, half_element_visits=10337058816))
        # Independently count the whole-O and whole-LSE digest pairs, not hashes
        # of sampled anchors, unique digests, or count of completed layers.
        for key in ('o_sha256', 'lse_sha256'):
            count = sum(k in row for w in self.walks for row in w['layers']
                        for k in ('all_'+key, 'poison_'+key))
            self.assertEqual(count, x['whole_stats']['calls'])
        self.assertIn('not measurements', self.report['scope'])

    def test_any_changed_receipt_or_call_path_fails_closed(self):
        original = Path.read_bytes
        for name in ('execution-gate.json', 'ts58_c123_20261210.json', 'walk-0.json', 'walk-1.json',
                     'walk-2.json', 'c123_native_prefix.py', 'long_block.py', 'c121_request_fused_steps.py',
                     'c113_full_fused_dit.py', 'c109_tail_layout.py', 'c107_confirmed_dit.py',
                     'c105_fused_tail.py', 'c64_fenced_decode_fa.py', 'c124_readonly_site.py'):
            def changed(path):
                return original(path) + (b' ' if path.name == name else b'')
            with self.subTest(name=name), patch.object(Path, 'read_bytes', changed):
                with self.assertRaisesRegex(ValueError, 'changed'):
                    cost.summary()

    def test_counterexamples_even_after_decoding(self):
        for step, index, mutate in (
            (0, 45, lambda z: z.update(rejected_control={})),
            (0, 45, lambda z: z['dense'].update(submitted_queries=56*12990)),
            (1, 37, lambda z: z.update(never_propagated_c79={})),
            (1, 37, lambda z: z.update(poison_o_sha256=z['all_o_sha256'], poison_lse_sha256=z['all_lse_sha256'])),
            (1, 37, lambda z: z.update(backend='sealed-C79')),
            (1, 44, lambda z: z.update(input_sha256='0'*64)),
            (1, 48, lambda z: z['domain'].update(examined_heads=55)),
            (2, 0, lambda z: z.update(poison_o_sha256='0'*64)),
            (2, 1, lambda z: z.pop('poison_lse_sha256')),
            (2, 2, lambda z: z['domain'].update(certified=1)),
            (2, 49, lambda z: z.update(backend='sealed-C109-dual-limb')),
            (2, 49, lambda z: z['domain'].update(certified=True)),
            (2, 49, lambda z: z['domain'].update(examined_heads=56)),
        ):
            with self.subTest(step=step, index=index):
                walk = deepcopy(self.walks[step])
                mutate(walk['layers'][index])
                with self.assertRaises(ValueError):
                    cost._walk(step, self.receipt['steps'][step], walk)

    def test_incomplete_or_mislabelled_walk(self):
        partial = self.walks[2]
        with self.assertRaises(ValueError):
            cost._walk(2, self.receipt['steps'][2], {**partial, 'layers': partial['layers'][:-1]})
        full = deepcopy(self.receipt['steps'][1])
        full['walk']['poison_launches'] = 13
        with self.assertRaises(ValueError):
            cost._walk(1, full, self.walks[1])


if __name__ == '__main__':
    unittest.main()
