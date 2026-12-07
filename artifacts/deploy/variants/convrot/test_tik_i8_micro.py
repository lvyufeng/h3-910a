"""CPU layout/oracle and SDK-emitter contract tests; do not compile a kernel."""

from contextlib import contextmanager
import struct
import unittest

if __package__:
    from . import tik_i8_micro as micro
    from .quant_oracle import make_gemm_fixture
else:
    import tik_i8_micro as micro
    from quant_oracle import make_gemm_fixture


class RecordingTik:
    scope_gm = "global"
    scope_cbuf = "local.L1"
    scope_cbuf_out = "local.L0C"
    scope_ubuf = "local.UB"

    def __init__(self):
        self.calls = []

    def Tik(self, *, disable_debug):
        self.calls.append(("Tik", disable_debug))
        return self

    def Tensor(self, dtype, shape, *, name, scope):
        self.calls.append(("Tensor", name, dtype, shape, scope))
        return name

    @contextmanager
    def for_range(self, begin, end, *, block_num):
        self.calls.append(("for_range", begin, end, block_num))
        yield

    def data_move(self, *args):
        self.calls.append(("data_move", *args))

    def matmul(self, *args, init_l1out):
        self.calls.append(("matmul", *args, init_l1out))

    def tensor_mov(self, *args):
        self.calls.append(("tensor_mov", *args))


def encode_device_words(logical_bytes):
    """Model a device write by assigning each element to its explicit offset."""
    raw = bytearray(micro.C_BYTES)
    for m in range(micro.M):
        for n in range(micro.N):
            dest = ((n >> 4) * 256 + m * 16 + (n & 15)) * 4
            src = (m * micro.N + n) * 4
            raw[dest : dest + 4] = logical_bytes[src : src + 4]
    return bytes(raw)


class TileContractTests(unittest.TestCase):
    def test_actual_blocked_operand_indices_and_signs(self):
        base = make_gemm_fixture()
        fixture = micro.make_tile_fixture(256)
        for key, logical, rows in (
            ("a_k1_m_k0", base["x_i8"], 16),
            ("b_k1_n_k0", base["weight_nk_i8"], 32),
        ):
            buf = fixture[key]
            for r in range(rows):
                for k in range(256):
                    offset = (k // 32 * rows + r) * 32 + k % 32
                    expected = logical[r][k] if r < len(logical) else 0
                    self.assertEqual(struct.unpack_from("<b", buf, offset)[0], expected)

    def test_two_output_tiles_and_signed_accumulator(self):
        for k in micro.K_VALUES:
            with self.subTest(k=k):
                fixture = micro.make_tile_fixture(k)
                raw = encode_device_words(fixture["expected_i32_mn"])
                report = micro.compare_acc(fixture, raw)
                self.assertEqual(report["words"], 512)
                self.assertTrue(report["exact_accumulator_match"])
                self.assertEqual(report["mismatching_i32_words"], 0)
                self.assertEqual(report["got_i32_mn_sha256"], report["expected_i32_mn_sha256"])
                logical = fixture["expected_i32_mn"]
                self.assertNotEqual(logical, raw)
                self.assertFalse(micro.compare_acc(fixture, logical)["exact_accumulator_match"])

    def test_fp32_roundtrip_is_detected_even_if_half_epilogue_would_hide_it(self):
        fixture = micro.make_tile_fixture(2048)
        raw = bytearray(encode_device_words(fixture["expected_i32_mn"]))
        offset = (256 + 8 * 16) * 4  # output[8, 16]
        value = struct.unpack_from("<i", raw, offset)[0]
        self.assertEqual(value, 2047 * 127 * 127 + 127 * 126)
        rounded = int(struct.unpack("<f", struct.pack("<f", value))[0])
        self.assertNotEqual(rounded, value)
        struct.pack_into("<i", raw, offset, rounded)
        report = micro.compare_acc(fixture, bytes(raw))
        self.assertFalse(report["exact_accumulator_match"])
        self.assertFalse(report["signed_witness_match"])
        self.assertEqual(report["mismatching_i32_words"], 1)
        self.assertEqual(report["max_abs_i32_difference"], 1)

    def test_fixed_budget_shape_and_signed_values_fail_closed(self):
        for k in (True, 0, 257, 4096):
            with self.subTest(k=k), self.assertRaises(ValueError):
                micro.make_tile_fixture(k)
        with self.assertRaises(ValueError):
            micro.pack_i8_blocked(((128,) * 256,) * 16, 256, 16)
        with self.assertRaises(ValueError):
            micro.decode_acc_n1_m_n0(bytes(micro.C_BYTES - 4))

    def test_emitter_has_no_cast_bias_build_or_direct_gm_fixpipe(self):
        for k in micro.K_VALUES:
            with self.subTest(k=k):
                sdk = RecordingTik()
                instance, name, inputs, outputs = micro.emit_kernel(sdk, k)
                self.assertIs(instance, sdk)
                self.assertEqual(name, f"h3_convrot_i8_m16_k{k}_n32")
                self.assertEqual(inputs, ("x_gm", "w_gm", "abi_aux0_gm", "abi_aux1_gm"))
                self.assertEqual(outputs, ("y_gm",))
                a, b, c = (k // 32, 16, 32), (k // 32, 32, 32), (2, 16, 16)
                self.assertEqual(sdk.calls, [
                    ("Tik", True),
                    ("Tensor", "x_gm", "int8", a, "global"),
                    ("Tensor", "w_gm", "int8", b, "global"),
                    ("Tensor", "abi_aux0_gm", "int8", (32,), "global"),
                    ("Tensor", "abi_aux1_gm", "int8", (32,), "global"),
                    ("Tensor", "y_gm", "int32", c, "global"),
                    ("for_range", 0, 1, 1),
                    ("Tensor", "x_l1", "int8", a, "local.L1"),
                    ("Tensor", "w_l1", "int8", b, "local.L1"),
                    ("Tensor", "y_l0c", "int32", c, "local.L0C"),
                    ("Tensor", "y_ub", "int32", c, "local.UB"),
                    ("data_move", "x_l1", "x_gm", 0, 1, 16 * k // 32, 0, 0),
                    ("data_move", "w_l1", "w_gm", 0, 1, 32 * k // 32, 0, 0),
                    ("matmul", "y_l0c", "x_l1", "w_l1", 16, k, 32, True),
                    ("tensor_mov", "y_ub", "y_l0c", "m", 1, 2, 0, 0),
                    ("data_move", "y_gm", "y_ub", 0, 1, 64, 0, 0),
                ])
                sdk.scope_cbuf_out = "unsupported"
                with self.assertRaises(ValueError):
                    micro.emit_kernel(sdk, k)

    def test_description_never_claims_hardware_or_precision(self):
        report = micro.describe()
        self.assertTrue(report["emitter_only"])
        self.assertIs(report["compiled_or_executed"], False)
        self.assertIs(report["native_kernel_dispatch_verified"], False)
        self.assertIs(report["precision_accepted"], False)
        self.assertEqual([x["shape_mkn"] for x in report["variants"]], [(16, 256, 32), (16, 2048, 32)])


if __name__ == "__main__":
    unittest.main()
