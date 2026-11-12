import csv
import tempfile
import unittest
from pathlib import Path

from tools.audit_celeba import audit


class AuditTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.images = self.root / "images"
        self.images.mkdir()
        for name in ("a.jpg", "b.jpg", "c.jpg"):
            (self.images / name).write_bytes(b"fixture")
        self.manifest = self.root / "manifest.csv"

    def write_rows(self, rows):
        with self.manifest.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=["image_id", "relative_hr_path", "split"])
            writer.writeheader()
            writer.writerows(rows)

    def test_counts_and_duplicate_guard(self):
        rows = [
            {"image_id": "1", "relative_hr_path": "a.jpg", "split": "train"},
            {"image_id": "2", "relative_hr_path": "b.jpg", "split": "val"},
            {"image_id": "3", "relative_hr_path": "c.jpg", "split": "test"},
        ]
        self.write_rows(rows)
        self.assertEqual(audit(self.manifest, self.images)["counts"], {"train": 1, "val": 1, "test": 1})
        rows[2]["image_id"] = "1"
        self.write_rows(rows)
        with self.assertRaisesRegex(ValueError, "Duplicate image_id"):
            audit(self.manifest, self.images)


if __name__ == "__main__":
    unittest.main()
