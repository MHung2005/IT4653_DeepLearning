"""Download and verify the released Track A/B checkpoints.

Checkpoint files are not committed to Git because their total is ~4.6 GB.  Upload
them to a GitHub release or Hugging Face repository, then run one of:

    python -m tools.fetch_checkpoints \
        --base-url https://github.com/<owner>/<repo>/releases/download/checkpoints-v1

    python -m tools.fetch_checkpoints --url-template \
        "https://huggingface.co/<owner>/face-sr-checkpoints/resolve/main/{path}"

Each file is checked against the SHA-256 and byte size recorded in
checkpoints/manifest.json.  Run `--verify-only` to check what is already present
without downloading anything.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import shutil
from typing import Iterable
import urllib.request
import json

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MANIFEST = REPO_ROOT / "checkpoints" / "manifest.json"


def _sha256_file(path: Path) -> str:
    import hashlib

    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _verify_file(entry: dict, path: Path) -> bool:
    if not path.is_file():
        return False
    return path.stat().st_size == entry["bytes"] and _sha256_file(path) == entry["sha256"]


def _download(entry: dict, dest: Path, url: str) -> None:
    part = dest.with_name(dest.name + ".part")
    request = urllib.request.Request(url, headers={"User-Agent": "face_sr-fetch"})
    total = 0
    try:
        with urllib.request.urlopen(request, timeout=60) as response, part.open("wb") as output:
            total = int(response.headers.get("Content-Length") or 0)
            written = 0
            block = 1024 * 1024
            while True:
                chunk = response.read(block)
                if not chunk:
                    break
                output.write(chunk)
                written += len(chunk)
                if total and written // (64 * 1024 * 1024) != (written - len(chunk)) // (64 * 1024 * 1024):
                    print(f"  {entry['path']}: {written / total:.1%}")
    except Exception:
        part.unlink(missing_ok=True)
        raise
    part.replace(dest)
    if not _verify_file(entry, dest):
        dest.unlink(missing_ok=True)
        raise RuntimeError(f"Downloaded file failed verification: {entry['path']}")


def _select_entries(manifest: dict, files: Iterable[str] | None, include_optional: bool) -> list[dict]:
    entries = list(manifest["files"])
    if files is not None:
        wanted = {str(Path(name)) for name in files}
        selected = [
            entry for entry in entries
            if entry["path"] in wanted or entry["asset"] in wanted or Path(entry["path"]).name in wanted
        ]
        if not selected:
            raise ValueError(f"No checkpoints matched {sorted(wanted)}")
        return selected
    selected = [entry for entry in entries if entry.get("required", True) or include_optional]
    if not selected:
        raise ValueError("No required checkpoints found in manifest")
    return selected


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--dest", type=Path, default=REPO_ROOT / "runs/checkpoints")
    parser.add_argument("--base-url", help="Base URL, e.g. GitHub release download or HF resolve/main URL")
    parser.add_argument("--url-template", help="URL template using {path} or {asset}; overrides --base-url")
    parser.add_argument("--source-dir", type=Path, help="Local directory containing checkpoints to copy")
    parser.add_argument("--files", nargs="+", help="Match by path, asset name, or basename")
    parser.add_argument("--include-optional", action="store_true")
    parser.add_argument("--verify-only", action="store_true")
    parser.add_argument("--force", action="store_true", help="Re-download/replace files that fail verification")
    args = parser.parse_args(argv)

    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    entries = _select_entries(manifest, args.files, args.include_optional)
    base_url = args.base_url or manifest["release"].get("github_base_url") or ""
    template = args.url_template or (f"{base_url.rstrip('/')}/{{asset}}" if base_url else "")
    if not template or any(placeholder in template for placeholder in ("<owner>", "<repo>")):
        if args.source_dir is None:
            parser.error(
                "Checkpoint URL is not configured. Fill the release owner/repo in checkpoints/manifest.json "
                "or pass --base-url / --url-template, or use --source-dir. See checkpoints/README.md."
            )
        template = ""

    missing: list[dict] = []
    mismatched: list[str] = []
    for entry in entries:
        dest = args.dest / entry["path"]
        if _verify_file(entry, dest):
            if args.files is not None or args.include_optional or entry.get("required", True):
                print(f"OK        {entry['path']}")
            continue
        if args.verify_only:
            (missing if not dest.is_file() else mismatched).append(entry["path"])
            continue
        if dest.is_file() and not args.force:
            mismatched.append(entry["path"])
            continue
        try:
            dest.parent.mkdir(parents=True, exist_ok=True)
            if args.source_dir is not None:
                for candidate in (args.source_dir / entry["path"], args.source_dir / entry["asset"],
                                  args.source_dir / Path(entry["path"]).name):
                    if candidate.is_file():
                        if not dest.exists() or candidate.resolve() != dest.resolve():
                            shutil.copy2(candidate, dest)
                        break
                else:
                    raise FileNotFoundError(f"Not found in --source-dir: {entry['path']}")
            else:
                url = template.format(path=entry["path"], asset=entry["asset"], base_url=base_url.rstrip('/'))
                print(f"Downloading {entry['path']}")
                _download(entry, dest, url)
            if not _verify_file(entry, dest):
                mismatched.append(entry["path"])
            else:
                print(f"Verified  {entry['path']}")
        except Exception as exc:
            mismatched.append(entry["path"])
            print(f"FAILED    {entry['path']}: {exc}")

    total = sum(entry["bytes"] for entry in entries)
    print(f"\n{len(entries)} checkpoint file(s), {total / 1024**3:.2f} GiB total")
    if missing:
        print(f"missing: {missing}")
    if mismatched:
        print(f"failed/mismatched: {mismatched}")
        return 1
    print("All checkpoints verified.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
