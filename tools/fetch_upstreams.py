"""Fetch the exact public research-code revisions used by this project."""

import argparse
import subprocess
from pathlib import Path


UPSTREAMS = {
    "sparnet": ("https://github.com/chaofengc/Face-SPARNet.git",
                "b1a09862b7b8048c5a2544c9efd52461796ec895", "Face-SPARNet"),
    "psfrgan": ("https://github.com/chaofengc/PSFRGAN.git",
                 "ab853cdc4957abe254f2b8831cb7b01aed2f68d8", "PSFRGAN"),
    "hifacegan": ("https://github.com/Lotayou/Face-Renovation.git",
                  "d7996608de9da325039ad71d6c73962941715d22", "Face-Renovation"),
}


def run(*args: str) -> str:
    return subprocess.check_output(args, text=True).strip()


def fetch(root: Path, selected: list[str]) -> None:
    root.mkdir(parents=True, exist_ok=True)
    for name in selected:
        url, commit, folder = UPSTREAMS[name]
        target = root / folder
        if not target.exists():
            run("git", "init", "-q", str(target))
            run("git", "-C", str(target), "remote", "add", "origin", url)
            run("git", "-C", str(target), "fetch", "-q", "--depth", "1", "origin", commit)
            run("git", "-C", str(target), "checkout", "-q", "FETCH_HEAD")
        actual = run("git", "-C", str(target), "rev-parse", "HEAD")
        if actual != commit:
            raise ValueError(f"{target} is at {actual}, expected {commit}")
        print(f"{name}: {target} @ {commit}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("external"))
    parser.add_argument("--models", nargs="+", choices=tuple(UPSTREAMS), default=["sparnet"])
    args = parser.parse_args()
    fetch(args.root, args.models)


if __name__ == "__main__":
    main()
