import csv
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image

from tools.build_face_masks import build, build_one


class FaceMaskTests(unittest.TestCase):
    def test_combines_components_in_official_order(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            annotations = root / "anno/0"
            annotations.mkdir(parents=True)
            skin = np.zeros((512, 512), dtype=np.uint8)
            nose = np.zeros_like(skin)
            skin[10:20, 10:20] = 255
            nose[15:25, 15:25] = 255
            Image.fromarray(skin).save(annotations / "00000_skin.png")
            Image.fromarray(nose).save(annotations / "00000_nose.png")
            result = build_one({"image_id": "0", "split": "train"},
                               annotations=root / "anno", output=root / "out")
            with Image.open(root / "out" / result["mask_path"]) as mask:
                array = np.asarray(mask)
            self.assertEqual(array[12, 12], 1)
            self.assertEqual(array[17, 17], 2)
            self.assertEqual(result["components"], "2")

    def test_requires_complete_project_manifest(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manifest = root / "manifest.csv"
            with manifest.open("w", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=("source", "image_id", "split"))
                writer.writeheader()
                writer.writerow({"source": "celebamask_hq", "image_id": "0", "split": "train"})
            with self.assertRaisesRegex(ValueError, "30,000"):
                build(manifest, root / "anno", root / "out", workers=1)


if __name__ == "__main__":
    unittest.main()
