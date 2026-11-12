import tempfile
import unittest
from pathlib import Path

from tools.prepare_data import ffhq_rows, ffhq_split


class FfhqManifestTests(unittest.TestCase):
    def test_split_boundaries(self):
        self.assertEqual(ffhq_split(59999), "train")
        self.assertEqual(ffhq_split(60000), "val")
        self.assertEqual(ffhq_split(64999), "val")
        self.assertEqual(ffhq_split(65000), "test")
        self.assertEqual(ffhq_split(69999), "test")
        with self.assertRaises(ValueError):
            ffhq_split(70000)

    def test_incomplete_ffhq_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "00000.png").write_bytes(b"fixture")
            with self.assertRaisesRegex(ValueError, "70,000 FFHQ IDs"):
                ffhq_rows(Path(tmp))


if __name__ == "__main__":
    unittest.main()
