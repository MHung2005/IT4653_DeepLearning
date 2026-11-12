import csv
import tempfile
import unittest
from pathlib import Path

from tools.freeze_benchmark import choose_validation_ids


class FreezeBenchmarkTests(unittest.TestCase):
    def test_deterministic_and_validation_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            manifest = Path(tmp) / "manifest.csv"
            with manifest.open("w", newline="", encoding="utf-8") as stream:
                writer = csv.DictWriter(stream, fieldnames=["source", "image_id", "split"])
                writer.writeheader()
                writer.writerows([
                    {"source": "a", "image_id": "1", "split": "train"},
                    {"source": "a", "image_id": "2", "split": "val"},
                    {"source": "a", "image_id": "3", "split": "val"},
                    {"source": "a", "image_id": "4", "split": "test"},
                ])
            first = choose_validation_ids(manifest, 2, 42)
            second = choose_validation_ids(manifest, 2, 42)
            self.assertEqual(first, second)
            self.assertEqual(set(first["ids"]), {"a:2", "a:3"})


if __name__ == "__main__":
    unittest.main()
