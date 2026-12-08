"""Offline checks for the on-disk layout parser and the offload map.

The parser is exercised on a synthetic header whose dtype counts, per-block byte
composition and payload total match the audited pins exactly, so the verification
path is covered without shipping or reading any tensor payload. The committed
receipt is checked for internal arithmetic and its pins.
"""
import hashlib
import json
from pathlib import Path
import struct
import unittest

if __package__:
    from . import weight_layout as wl
else:
    import weight_layout as wl

HERE = Path(__file__).resolve().parent


def synthetic_tensors():
    """A synthetic header matching the audited counts, shapes and byte totals."""
    tensors = {}
    block_f16 = [774_144, 96_768]                       # elements -> 1,741,824 bytes
    block_bf16 = [128, 128, 5_376, 5_376]               # -> 22,016 bytes
    block_scales = {'attn.qkv_proj': 21_504, 'attn.out_proj': 5_376,
                    'mlp.fc1': 28_672, 'mlp.fc2': 5_376}
    for index in range(wl.BLOCKS):
        for family, shape in wl.I8_FAMILIES.items():
            tensors[f'blocks.{index}.{family}'] = {'dtype': 'I8', 'shape': list(shape)}
        for family, rows in block_scales.items():
            tensors[f'blocks.{index}.{family}.weight_scale'] = {
                'dtype': 'F32', 'shape': [rows, 1]}
        for offset, elements in enumerate(block_f16):
            tensors[f'blocks.{index}.adaln.{offset}'] = {'dtype': 'F16', 'shape': [elements]}
        for offset, elements in enumerate(block_bf16):
            tensors[f'blocks.{index}.norm.{offset}'] = {'dtype': 'BF16', 'shape': [elements]}
        for offset in range(4):
            tensors[f'blocks.{index}.q{offset}.comfy_quant'] = {'dtype': 'U8', 'shape': [72]}
    global_bf16 = [40_000_000] * 19 + [38_266_624]       # elements
    for offset, elements in enumerate(global_bf16):
        tensors[f'global_bf16.{offset}'] = {'dtype': 'BF16', 'shape': [elements]}
    global_f32 = [139_536] * 9 + [139_528]
    for offset, elements in enumerate(global_f32):
        tensors[f'global_f32.{offset}'] = {'dtype': 'F32', 'shape': [elements]}
    for offset, elements in enumerate((48_384, 48_384)):
        tensors[f'global_f16.{offset}'] = {'dtype': 'F16', 'shape': [elements]}
    cursor = 0
    for name in sorted(tensors):
        value = tensors[name]
        size = wl.DTYPE_SIZES[value['dtype']]
        for dim in value['shape']:
            size *= dim
        value['data_offsets'] = [cursor, cursor + size]
        cursor += size
    return tensors, cursor


def raw_from(tensors, payload_bytes):
    body = json.dumps(dict(tensors, __metadata__={'format': 'pt'}), sort_keys=True).encode()
    return struct.pack('<Q', len(body)) + body, hashlib.sha256(body).hexdigest()


class Parsing(unittest.TestCase):
    def build(self):
        tensors, payload = synthetic_tensors()
        self.assertEqual(payload, wl.PAYLOAD_BYTES)
        raw, digest = raw_from(tensors, payload)
        return raw, digest, tensors

    def test_synthetic_header_parses_and_verifies(self):
        raw, digest, _ = self.build()
        header = wl.parse_header(raw, expected_json_sha256=digest)
        self.assertEqual(header['json_bytes'], len(raw) - 8)
        self.assertEqual(header['payload_bytes'], wl.PAYLOAD_BYTES)
        facts = wl.verify(header)
        self.assertEqual(facts['dtype_counts'], wl.DTYPE_COUNTS)
        self.assertEqual(facts['i8_total_bytes'], wl.I8_TOTAL_BYTES)
        self.assertEqual(facts['block_bytes'], wl.BLOCK_BYTES)
        self.assertEqual(facts['block_dtype_bytes']['I8'], 385_351_680)
        self.assertEqual(facts['block_dtype_bytes']['F16'], 1_741_824)
        self.assertEqual(facts['global_tensors'], 32)
        self.assertEqual(facts['global_bytes'], 1_602_308_192)

    def test_pin_mismatch_and_malformed_headers_are_rejected(self):
        raw, digest, _ = self.build()
        with self.assertRaisesRegex(wl.LayoutError, 'header_sha256'):
            wl.parse_header(raw, expected_json_sha256='0' * 64)
        with self.assertRaisesRegex(wl.LayoutError, 'header_length'):
            wl.parse_header(raw[:-4], expected_json_sha256=digest)
        with self.assertRaisesRegex(wl.LayoutError, 'too_short'):
            wl.parse_header(b'<8', expected_json_sha256=digest)
        with self.assertRaisesRegex(wl.LayoutError, 'raw_not_bytes'):
            wl.parse_header('not bytes', expected_json_sha256=digest)

    def test_size_gap_overlap_and_dtype_mutations_are_rejected(self):
        raw, digest, tensors = self.build()
        cases = []
        mutated = dict(tensors)
        mutated['global_f16.0'] = dict(mutated['global_f16.0'], shape=[96_769])
        cases.append(('tensor_size_mismatch:global_f16.0', mutated))
        mutated = dict(tensors)
        beginning, ending = mutated['global_f16.0']['data_offsets']
        mutated['global_f16.0'] = dict(mutated['global_f16.0'],
                                       data_offsets=[beginning + 2, ending + 2])
        cases.append(('gap_or_overlap', mutated))
        mutated = dict(tensors)
        mutated['global_f16.0'] = dict(mutated['global_f16.0'], dtype='I5')
        cases.append(('unknown_dtype:I5', mutated))
        for code, mutated in cases:
            body = json.dumps(mutated).encode()
            malformed = struct.pack('<Q', len(body)) + body
            with self.subTest(code=code), self.assertRaisesRegex(wl.LayoutError, code):
                wl.parse_header(malformed, expected_json_sha256=hashlib.sha256(body).hexdigest())

    def test_audited_fact_failures_are_reported(self):
        raw, digest, _ = self.build()
        header = wl.parse_header(raw, expected_json_sha256=digest)
        broken = json.loads(json.dumps(header))
        broken['tensors']['global_f16.0'] = dict(broken['tensors']['global_f16.0'],
                                                 dtype='BF16', shape=[48_384])
        with self.assertRaisesRegex(wl.LayoutError, 'tensor_size_mismatch|dtype_counts'):
            wl.verify(broken)
        dropped = json.loads(json.dumps(header))
        dropped['tensors'].pop('blocks.7.attn.qkv_proj.weight')
        with self.assertRaisesRegex(wl.LayoutError, 'dtype_counts|family_copies'):
            wl.verify(dropped)


class Offload(unittest.TestCase):
    def test_recipe_partitions_the_payload_exactly(self):
        tensors, _ = synthetic_tensors()
        header = {'tensors': tensors}
        mapping = wl.offload_map(header, resident_blocks=10)
        self.assertEqual(mapping['resident_blocks'], list(range(10)))
        self.assertEqual(mapping['streamed_blocks'], list(range(10, 50)))
        self.assertEqual(mapping['streamed_bytes_per_forward'], 40 * wl.BLOCK_BYTES)
        self.assertEqual(mapping['streamed_bytes_per_forward'], 15_494_380_800)
        self.assertEqual(mapping['resident_block_bytes'], 10 * wl.BLOCK_BYTES)
        self.assertEqual(mapping['global_bytes'], 1_602_308_192)
        self.assertEqual(mapping['resident_footprint_bytes'],
                         10 * wl.BLOCK_BYTES + 1_602_308_192)
        self.assertEqual(mapping['global_bytes'] + 50 * wl.BLOCK_BYTES, wl.PAYLOAD_BYTES)
        self.assertAlmostEqual(mapping['streamed_share_of_payload'], 0.73887319, places=8)
        self.assertEqual(mapping['streamed_bytes_per_clip_50_forwards'], 774_719_040_000)

    def test_resident_choices_are_monotone_and_bounded(self):
        tensors, _ = synthetic_tensors()
        header = {'tensors': tensors}
        streamed = [wl.offload_map(header, blocks)['streamed_bytes_per_forward']
                    for blocks in range(51)]
        self.assertEqual(streamed, sorted(streamed, reverse=True))
        self.assertEqual(streamed[0], 50 * wl.BLOCK_BYTES)
        self.assertEqual(streamed[-1], 0)
        with self.assertRaisesRegex(wl.LayoutError, 'resident_out_of_range'):
            wl.offload_map(header, 51)

    def test_block_ranges_are_contiguous_within_a_block(self):
        tensors, _ = synthetic_tensors()
        ranges = wl.block_ranges(tensors, 3)
        self.assertEqual(len(ranges), 18)
        for earlier, later in zip(ranges, ranges[1:]):
            self.assertEqual(earlier['end'], later['begin'])
        self.assertEqual(sum(row['end'] - row['begin'] for row in ranges), wl.BLOCK_BYTES)


class Receipt(unittest.TestCase):
    def test_committed_receipt_is_arithmetically_consistent(self):
        receipt = json.loads((HERE / 'weight_layout_20261208.json').read_text())
        pins = receipt['pins']
        self.assertEqual(pins['header_json_sha256'], wl.HEADER_JSON_SHA256)
        self.assertEqual(pins['header_json_bytes'], 95_416)
        self.assertEqual(pins['file_bytes'], 20_970_379_616)
        self.assertEqual(pins['payload_bytes'], 20_970_284_192)
        verified = receipt['verified']
        self.assertEqual(verified['dtype_counts'], wl.DTYPE_COUNTS)
        self.assertEqual(verified['i8_total_bytes'], wl.I8_TOTAL_BYTES)
        self.assertEqual(verified['block_bytes'], wl.BLOCK_BYTES)
        self.assertEqual(verified['block_dtype_bytes'],
                         {'I8': 385_351_680, 'BF16': 22_016, 'F16': 1_741_824,
                          'F32': 243_712, 'U8': 288})
        mapping = receipt['offload_map']
        self.assertEqual(mapping['streamed_bytes_per_forward'], 15_494_380_800)
        self.assertEqual(mapping['resident_footprint_bytes'], 5_475_903_392)
        self.assertEqual(verified['global_bytes'] + 50 * verified['block_bytes'],
                         pins['payload_bytes'])
        for family, shape in wl.I8_FAMILIES.items():
            entry = receipt['i8_families'][family]
            self.assertEqual(entry['shape_nk'], list(shape))
            self.assertEqual(entry['bytes'], shape[0] * shape[1] * 50)
        for index in ('0', '49'):
            witness = receipt['block_witnesses'][index]
            self.assertEqual(witness['ranges'], 18)
            self.assertGreater(witness['last']['end'], witness['first']['begin'])

    def test_receipt_states_the_metadata_boundary(self):
        receipt = json.loads((HERE / 'weight_layout_20261208.json').read_text())
        self.assertIn('no tensor payload', receipt['source'])
        self.assertEqual(len(receipt['not_claimable']), 3)


if __name__ == '__main__':
    unittest.main()