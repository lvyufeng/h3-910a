from pathlib import Path
import tempfile
import unittest

from artifacts.deploy import h3_encoder_fp16_candidate as candidate


REFERENCE = Path(__file__).resolve().parents[1] / "diagnostics" / "round124"
BEFORE = REFERENCE / "NPU_encoder_before124.py"
EXECUTED = REFERENCE / "NPU_encoder_FP16_executed124.py"


class EncoderAlignment(unittest.TestCase):
    def test_candidate_matches_executed_r124_byte_for_byte(self):
        self.assertEqual(candidate.aligned_source(BEFORE.read_bytes()), EXECUTED.read_bytes())

    def test_refuses_unpinned_or_already_modified_source(self):
        for data in (BEFORE.read_bytes() + b"\n", EXECUTED.read_bytes()):
            with self.subTest():
                with self.assertRaises(ValueError):
                    candidate.aligned_source(data)

    def test_writes_only_new_destination(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "encoder_candidate.py"
            candidate.build_candidate(BEFORE, out)
            self.assertEqual(out.read_bytes(), EXECUTED.read_bytes())
            with self.assertRaises(FileExistsError):
                candidate.build_candidate(BEFORE, out)
            self.assertEqual(out.read_bytes(), EXECUTED.read_bytes())

    def test_refuses_symlink_destination(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            target = root / "encoder.py"
            target.write_bytes(BEFORE.read_bytes())
            link = root / "candidate.py"
            link.symlink_to(target)
            with self.assertRaises(FileExistsError):
                candidate.build_candidate(BEFORE, link)
            self.assertEqual(target.read_bytes(), BEFORE.read_bytes())


if __name__ == "__main__":
    unittest.main()
