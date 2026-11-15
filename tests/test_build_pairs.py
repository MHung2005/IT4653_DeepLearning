import csv
import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from PIL import Image

from face_sr.pairs import FacePairs
from face_sr.source_pairs import FaceSourcePairs
from tools.build_pairs import build_pairs, read_manifest


class BuildPairsTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        images = self.root / "images"
        images.mkdir()
        Image.new("RGB", (1024, 1024), (128, 64, 32)).save(images / "1.png")
        Image.new("RGB", (1024, 1024), (30, 80, 140)).save(images / "2.png")
        self.manifest = self.root / "manifest.csv"
        with self.manifest.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=["source", "image_id", "split", "relative_hr_path"])
            writer.writeheader()
            writer.writerows([
                {"source": "celebamask_hq", "image_id": "1", "split": "val", "relative_hr_path": "1.png"},
                {"source": "celebamask_hq", "image_id": "2", "split": "test", "relative_hr_path": "2.png"},
            ])
        checksum = hashlib.sha256(self.manifest.read_bytes()).hexdigest()
        self.sources = self.root / "sources.json"
        self.sources.write_text(json.dumps({"combined_manifest_sha256": checksum, "roots": {"celebamask_hq": str(images)}}))
        self.benchmark = self.root / "benchmark.json"
        self.benchmark.write_text(json.dumps({"manifest_sha256": checksum, "split": "val", "count": 1, "ids": ["celebamask_hq:1"]}))

    def test_benchmark_pair_is_repeatable_and_excludes_test(self):
        output = self.root / "pairs"
        first = build_pairs(self.manifest, self.sources, output, self.benchmark)
        second = build_pairs(self.manifest, self.sources, output, self.benchmark)
        self.assertEqual(first["manifest_sha256"], second["manifest_sha256"])
        with (output / "pairs.csv").open(newline="", encoding="utf-8") as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["split"], "val")
        with Image.open(output / rows[0]["hr_path"]) as hr, Image.open(output / rows[0]["lr_path"]) as lr:
            self.assertEqual(hr.size, (512, 512))
            self.assertEqual(lr.size, (128, 128))
            self.assertEqual(lr.resize((512, 512), Image.Resampling.BICUBIC).size, hr.size)

    def test_rejects_benchmark_pointing_to_test(self):
        data = json.loads(self.benchmark.read_text())
        data["ids"] = ["celebamask_hq:2"]
        self.benchmark.write_text(json.dumps(data))
        with self.assertRaisesRegex(ValueError, "wrong split"):
            read_manifest(self.manifest, self.sources, self.benchmark)

    def test_rejects_changed_source_manifest(self):
        self.manifest.write_text(self.manifest.read_text() + "\n")
        with self.assertRaisesRegex(ValueError, "checksum differs"):
            read_manifest(self.manifest, self.sources)

    def test_rebuilds_pair_when_source_image_changes(self):
        output = self.root / "pairs"
        build_pairs(self.manifest, self.sources, output, self.benchmark)
        with (output / "pairs.csv").open(newline="") as stream:
            before = next(csv.DictReader(stream))
        Image.new("RGB", (1024, 1024), (0, 255, 0)).save(self.root / "images/1.png")
        build_pairs(self.manifest, self.sources, output, self.benchmark)
        with (output / "pairs.csv").open(newline="") as stream:
            after = next(csv.DictReader(stream))
        self.assertNotEqual(before["source_sha256"], after["source_sha256"])
        self.assertNotEqual(before["hr_sha256"], after["hr_sha256"])

    def test_on_the_fly_pair_matches_frozen_png_pair(self):
        output = self.root / "pairs"
        build_pairs(self.manifest, self.sources, output, self.benchmark)
        from_source = FaceSourcePairs(self.manifest, self.sources, self.root / "images", "val")[0]
        from_png = FacePairs(output, "val")[0]
        self.assertEqual(from_source["id"], from_png["id"])
        self.assertTrue((from_source["lr"] == from_png["lr"]).all().item())
        self.assertTrue((from_source["hr"] == from_png["hr"]).all().item())


if __name__ == "__main__":
    unittest.main()
