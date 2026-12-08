"""Offline checks for the host-side packers, including equivalence to B05."""
import struct
import unittest

if __package__:
    from . import production_packer as packer
    from . import qkv_i8_slab as b05
    from . import production_l1_plan as l1plan
else:
    import production_packer as packer
    import qkv_i8_slab as b05
    import production_l1_plan as l1plan


def ramp(length, start=0):
    return bytes((start + index) & 0xFF for index in range(length))


class EquivalenceWithB05(unittest.TestCase):
    """At the validated shape the generic packers must match the verified ones."""

    def test_activation_packing_matches_b05_at_16_5376(self):
        source = ramp(b05.M * b05.K, 7)
        self.assertEqual(packer.pack_activation(source, b05.M, b05.K),
                         b05.pack_activation_i8(source))

    def test_weight_panel_packing_matches_b05_for_several_panels(self):
        panel_length = b05.PANEL * b05.K
        for panel in (0, 1, 42):
            source = ramp(panel_length, panel)
            self.assertEqual(packer.pack_weight_panel(source, b05.K),
                             b05.pack_weight_panel_i8(source))

    def test_output_unpack_inverts_the_verified_blocked_layout(self):
        rows, n = b05.M, b05.PANEL
        logical = [[(row * n + column) - 5 for column in range(n)] for row in range(rows)]
        blocked = bytearray()
        for tile in range(n // 16):
            for row in range(rows):
                for lane in range(16):
                    blocked += struct.pack('<i', logical[row][tile * 16 + lane])
        unpacked = packer.unpack_output(bytes(blocked), rows, n)
        expected = b''.join(struct.pack('<i', value) for row in logical for value in row)
        self.assertEqual(unpacked, expected)


class Permutation(unittest.TestCase):
    def test_every_activation_byte_appears_once_in_the_right_place(self):
        rows, k = 4, 64
        source = ramp(rows * k)
        packed = packer.pack_activation(source, rows, k)
        self.assertEqual(len(packed), rows * k)
        for index in range(k // 32):
            for row in range(rows):
                for lane in range(32):
                    got = packed[(index * rows + row) * 32 + lane]
                    self.assertEqual(got, source[row * k + index * 32 + lane])

    def test_weight_panels_lay_out_successively(self):
        n, k = 128, 64
        source = ramp(n * k)
        packed = packer.pack_weight(source, n, k)
        self.assertEqual(len(packed), n * k)
        first = packer.pack_weight_panel(source[:64 * k], k)
        second = packer.pack_weight_panel(source[64 * k:], k)
        self.assertEqual(packed, first + second)

    def test_output_unpack_round_trip_against_a_second_implementation(self):
        rows, n = 5, 32
        values = [[(row * 7 + column * 3) - 40 for column in range(n)] for row in range(rows)]
        blocked = bytearray(rows * n * 4)
        for tile in range(n // 16):
            for row in range(rows):
                for lane in range(16):
                    position = ((tile * rows + row) * 16 + lane) * 4
                    blocked[position:position + 4] = struct.pack('<i', values[row][tile * 16 + lane])
        dense = packer.unpack_output(bytes(blocked), rows, n)
        for row in range(rows):
            for column in range(n):
                offset = (row * n + column) * 4
                self.assertEqual(struct.unpack_from('<i', dense, offset)[0], values[row][column])

    def test_permutation_is_value_independent(self):
        rows, k = 2, 32
        self.assertEqual(packer.pack_activation(bytes(rows * k), rows, k), bytes(rows * k))
        ones = bytes([0xFF]) * (rows * k)
        self.assertEqual(packer.pack_activation(ones, rows, k), bytes([0xFF]) * (rows * k))


class Chunks(unittest.TestCase):
    def test_chunk_offsets_cover_the_packed_activation_and_panel(self):
        for name, k in l1plan.SHAPES.items():
            chosen = l1plan.schedule(256, k)
            offsets = packer.chunk_offsets(256, k, chosen['k_chunk'])
            self.assertEqual(offsets['k_chunks'], chosen['k_iterations'])
            activation = offsets['activation']
            self.assertEqual(activation[0]['offset'], 0)
            self.assertEqual(activation[-1]['offset'] + activation[-1]['length'], 256 * k)
            for earlier, later in zip(activation, activation[1:]):
                self.assertEqual(earlier['offset'] + earlier['length'], later['offset'])
            weight = offsets['weight']
            self.assertEqual(weight[-1]['offset'] + weight[-1]['length'], 64 * k)
            with self.subTest(shape=name):
                self.assertEqual(offset_span(offsets['weight']),
                                 [entry['offset'] for entry in weight] +
                                 [weight[-1]['offset'] + weight[-1]['length']])

    def test_chunk_offsets_match_the_emitter_slicing_rule(self):
        rows, k, k_chunk = 256, 5376, 1344
        offsets = packer.chunk_offsets(rows, k, k_chunk)
        for entry in offsets['activation']:
            self.assertEqual(entry['offset'], entry['chunk'] * rows * k_chunk)
            self.assertEqual(entry['length'], rows * k_chunk)
        for entry in offsets['weight']:
            self.assertEqual(entry['offset'], entry['chunk'] * 64 * k_chunk)
            self.assertEqual(entry['length'], 64 * k_chunk)

    def test_bad_chunks_are_refused(self):
        for rows, k, k_chunk, code in ((256, 5376, 512, 'k_chunk_does_not_divide_K'),
                                       (256, 5376, 0, 'bad_k_chunk'),
                                       (256, 5376, 100, 'bad_k_chunk')):
            with self.subTest(code=code), self.assertRaises(packer.PackError):
                packer.chunk_offsets(rows, k, k_chunk)


class Validation(unittest.TestCase):
    def test_shape_errors_are_constant_codes(self):
        cases = ((lambda: packer.pack_activation(b'', 2, 32), 'activation_bytes_length'),
                 (lambda: packer.pack_activation(b'\x00' * 64, 2, 40), 'k_not_multiple_of_32'),
                 (lambda: packer.pack_weight(b'\x00' * 64, 8, 8), 'n_not_multiple_of_64'),
                 (lambda: packer.pack_weight_panel(b'\x00' * 4, 8, panel=9),
                  'panel_not_16_multiple'),
                 (lambda: packer.unpack_output(b'', 1, 8), 'n_not_multiple_of_16'),
                 (lambda: packer.unpack_output(b'', 1, 16), 'output_bytes_length'))
        for call, code in cases:
            with self.subTest(code=code), self.assertRaisesRegex(packer.PackError, code):
                call()

    def test_production_shapes_pack_to_the_expected_sizes(self):
        for k, n in ((5376, 21504), (7168, 5376), (5376, 28672), (14336, 5376)):
            with self.subTest(k=k, n=n):
                activation = packer.pack_activation(ramp(16 * k), 16, k)
                self.assertEqual(len(activation), 16 * k)
                panel = packer.pack_weight_panel(ramp(64 * k), k)
                self.assertEqual(len(panel), 64 * k)
                offsets = packer.chunk_offsets(16, k, k)
                self.assertEqual(offsets['weight'][0]['length'], 64 * k)


class Receipt(unittest.TestCase):
    def test_receipt_states_the_contract_and_boundaries(self):
        receipt = packer.packer_receipt()
        self.assertEqual(receipt['contract']['activation'],
                         'dense [rows,K] -> GM [K/32, rows, 32], k1-major, 32-byte columns')
        self.assertIn('B05', receipt['equivalence'])
        self.assertEqual(set(receipt['shapes_covered']), {'qkv', 'out', 'mlp_up', 'mlp_down'})
        self.assertEqual(len(receipt['not_claimable']), 2)


def offset_span(entries):
    return [entry['offset'] for entry in entries] + [entries[-1]['offset'] + entries[-1]['length']]


if __name__ == '__main__':
    unittest.main()