import hashlib
import json
import shutil
import tempfile
import unittest
from pathlib import Path

from tools import fetch_checkpoints


class FetchCheckpointsTest(unittest.TestCase):
    def test_verify_only_accepts_source_dir(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source = root / "source"
            destination = root / "destination" / "nested"
            source.mkdir()
            destination.mkdir(parents=True)
            blob = source / "blob.bin"
            blob.write_bytes(b"checkpoint bytes")
            digest = hashlib.sha256(blob.read_bytes()).hexdigest()
            manifest = root / "manifest.json"
            manifest.write_text(json.dumps({
                "release": {"github_base_url": ""},
                "files": [{
                    "path": "nested/blob.bin",
                    "asset": "blob.bin",
                    "bytes": blob.stat().st_size,
                    "sha256": digest,
                    "required": True,
                }],
            }))
            exit_code = fetch_checkpoints.main([
                "--manifest", str(manifest),
                "--dest", str(destination),
                "--source-dir", str(source),
            ])
            self.assertEqual(exit_code, 0)
            self.assertTrue((destination / "nested/blob.bin").is_file())

    def test_select_entries_filters_optional(self):
        entries = [
            {"path": "a.pt", "asset": "a.pt", "required": True},
            {"path": "b.pt", "asset": "b.pt", "required": False},
        ]
        selected = fetch_checkpoints._select_entries({"files": entries}, None, False)
        self.assertEqual([entry["path"] for entry in selected], ["a.pt"])
        selected_all = fetch_checkpoints._select_entries({"files": entries}, None, True)
        self.assertEqual([entry["path"] for entry in selected_all], ["a.pt", "b.pt"])

    def test_select_entries_rejects_missing_matches(self):
        with self.assertRaises(ValueError):
            fetch_checkpoints._select_entries({"files": []}, ["missing.pt"], False)


if __name__ == "__main__":
    unittest.main()
