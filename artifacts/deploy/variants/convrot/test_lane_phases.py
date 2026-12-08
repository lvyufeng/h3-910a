"""Offline checks for the per-lane phase and traffic plan."""
import json
from fractions import Fraction
from pathlib import Path
import unittest

if __package__:
    from . import lane_phases as lane
    from . import hbm_budget as hbm
else:
    import lane_phases as lane
    import hbm_budget as hbm

HERE = Path(__file__).resolve().parent


class Encoder(unittest.TestCase):
    def test_layer_bytes_divide_the_pinned_encoder(self):
        self.assertEqual(lane.encoder_layer_bytes(64), Fraction(lane.TEXT_ENCODER_BYTES, 64))
        self.assertEqual(lane.encoder_layer_bytes(64) * 64, lane.TEXT_ENCODER_BYTES)
        with self.assertRaisesRegex(lane.PhaseError, 'bad_layer_count'):
            lane.encoder_layer_bytes(0)

    def test_encoder_facts_are_the_baseline_pins(self):
        self.assertEqual(lane.TEXT_ENCODER_BYTES, 66_714_912_872)
        self.assertEqual(lane.TEXT_ENCODER_SHARDS, 14)
        self.assertEqual(lane.TEXT_ENCODER_MODEL_TYPE, 'qwen3_vl')
        self.assertEqual(lane.AUDIO_VAE_BYTES, 605_429_308)
        self.assertTrue(lane.VIDEO_VAE_BYTES_UNKNOWN)


class Phases(unittest.TestCase):
    def test_two_recipes_differ_only_in_the_dit_phase(self):
        resident = lane.phases('all_resident')
        streamed = lane.phases('offload_10_40')
        names = lambda entry: [phase['name'] for phase in entry['phases']]
        self.assertEqual(names(resident), ['text_encode', 'dit_denoise', 'vae_decode'])
        self.assertEqual(names(resident), names(streamed))
        self.assertEqual(resident['phases'][0]['streamed_bytes'],
                         streamed['phases'][0]['streamed_bytes'])
        self.assertEqual(resident['phases'][1]['streamed_bytes'], 0)
        self.assertEqual(streamed['phases'][1]['streamed_bytes'],
                         lane.STREAMED_PER_FORWARD * lane.FORWARDS_PER_CLIP)

    def test_residency_reflects_the_recipe(self):
        resident = lane.phases('all_resident')['phases'][1]
        streamed = lane.phases('offload_10_40')['phases'][1]
        self.assertEqual(resident['kept_on_card'], ['all 50 blocks'])
        self.assertEqual(streamed['kept_on_card'], ['blocks 0-9'])
        self.assertEqual(resident['max_single_resident'], 0)
        self.assertEqual(streamed['max_single_resident'], lane.STREAMED_PER_FORWARD)

    def test_unknown_video_vae_is_priced_as_zero_and_named(self):
        entry = lane.phases('all_resident')
        self.assertEqual(entry['phases'][2]['streamed_bytes'], lane.AUDIO_VAE_BYTES)
        self.assertIn('unknown', entry['phases'][2]['note'])
        priced = lane.phases('all_resident', video_vae_bytes=1_000_000_000)
        self.assertEqual(priced['phases'][2]['streamed_bytes'],
                         lane.AUDIO_VAE_BYTES + 1_000_000_000)

    def test_unknown_recipe_is_refused(self):
        with self.assertRaisesRegex(lane.PhaseError, 'unknown_recipe'):
            lane.phases('stream_everything')


class Traffic(unittest.TestCase):
    def test_all_resident_keeps_only_encoder_and_vae_traffic(self):
        entry = lane.per_clip_traffic('all_resident')
        self.assertEqual(entry['by_phase']['dit_denoise'], 0)
        self.assertEqual(entry['by_phase']['text_encode'], lane.TEXT_ENCODER_BYTES)
        self.assertEqual(entry['streamed_bytes_per_clip'],
                         lane.TEXT_ENCODER_BYTES + lane.AUDIO_VAE_BYTES)
        self.assertEqual(entry['dit_share'], 0.0)
        self.assertGreater(entry['encoder_share'], 0.99)

    def test_offloaded_recipe_is_dominated_by_the_dit(self):
        entry = lane.per_clip_traffic('offload_10_40')
        dit = lane.STREAMED_PER_FORWARD * lane.FORWARDS_PER_CLIP
        self.assertEqual(entry['by_phase']['dit_denoise'], dit)
        self.assertEqual(entry['streamed_bytes_per_clip'],
                         dit + lane.TEXT_ENCODER_BYTES + lane.AUDIO_VAE_BYTES)
        self.assertGreater(entry['dit_share'], 0.9)
        self.assertGreater(entry['streamed_bytes_per_clip'],
                           10 * entry['by_phase']['text_encode'])

    def test_the_two_recipes_differ_by_the_streamed_blocks_only(self):
        resident = lane.per_clip_traffic('all_resident')['streamed_bytes_per_clip']
        offloaded = lane.per_clip_traffic('offload_10_40')['streamed_bytes_per_clip']
        self.assertEqual(offloaded - resident, 774_719_040_000)

    def test_eight_lanes_multiply_the_same_clip_traffic(self):
        entry = lane.lane_round_eight('all_resident')
        self.assertEqual(entry['lanes'], 8)
        self.assertEqual(entry['streamed_bytes_per_round'],
                         entry['streamed_bytes_per_clip'] * 8)
        with self.assertRaisesRegex(lane.PhaseError, 'bad_lane_count'):
            lane.lane_round_eight('all_resident', 0)


class Headroom(unittest.TestCase):
    def test_streamed_encoder_layer_fits_beside_the_resident_dit(self):
        entry = lane.hbm_headroom('all_resident')
        self.assertTrue(entry['fits'])
        self.assertGreater(entry['headroom_after_resident_bytes'],
                           entry['encoder_layer_bytes'])
        self.assertEqual(entry['capacity_bytes'], hbm.HBM_CAPACITY['ascend910a'])

    def test_offloaded_recipe_leaves_more_headroom(self):
        resident = lane.hbm_headroom('all_resident')
        offloaded = lane.hbm_headroom('offload_10_40')
        self.assertGreater(offloaded['headroom_after_resident_bytes'],
                           resident['headroom_after_resident_bytes'])
        self.assertTrue(offloaded['fits'])


class Floor(unittest.TestCase):
    def test_clip_floor_matches_the_roofline_number(self):
        floor = lane.clip_floor_seconds('ascend910a', 1.0)
        self.assertEqual(floor, Fraction(lane.CLIP_FLOOR_OPS, 512_000_000_000_000))
        self.assertAlmostEqual(float(floor), 42.82, places=1)
        self.assertAlmostEqual(float(lane.clip_floor_seconds('ascend910a', 0.285)), 150.2, places=1)

    def test_floor_rejects_bad_inputs(self):
        with self.assertRaisesRegex(lane.PhaseError, 'unknown_card'):
            lane.clip_floor_seconds('some-gpu')
        with self.assertRaisesRegex(lane.PhaseError, 'bad_efficiency'):
            lane.clip_floor_seconds('ascend910a', 0)


class Receipt(unittest.TestCase):
    def test_committed_receipt_reproduces(self):
        committed = json.loads((HERE / 'lane_phases_20261208.json').read_text())
        self.assertEqual(committed, lane.lane_phases_receipt())
        self.assertEqual(committed['pins']['text_encoder_bytes'], 66_714_912_872)
        self.assertEqual(len(committed['not_claimable']), 3)
        self.assertIn('not a bandwidth', ' '.join(committed['not_claimable']).lower())


if __name__ == '__main__':
    unittest.main()