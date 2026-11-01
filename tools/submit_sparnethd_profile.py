"""SPARNetHD-Style 100-Step Profiling Submission Script for Deployed Modal App.

Submits a detached profiling call to the deployed Modal app 'face-sr-sparnethd-profile'.
Features:
  - Provenance tracking: logs Git commit, source checkpoint SHA-256, and submission timestamp.
  - Double-submission guard: prevents accidental duplicate submissions unless --force is provided.
  - Dry-run mode: allows inspecting parameters without launching.
  - Durability: spawns detached execution on deployed app.
"""

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from typing import Optional


def compute_file_sha256(path: Path) -> Optional[str]:
    """Compute SHA-256 checksum of a file."""
    if not path.is_file():
        return None
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def get_git_commit() -> str:
    """Get current git commit hash."""
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL
        ).decode().strip()
    except Exception:
        return "unknown"


def main():
    parser = argparse.ArgumentParser(description="Submit background profiling call for deployed SPARNetHD Modal app.")
    parser.add_argument("--force", action="store_true", help="Force submission even if a prior submission is recorded.")
    parser.add_argument("--dry-run", action="store_true", help="Inspect submission parameters without calling Modal.")
    parser.add_argument("--app-name", type=str, default="face-sr-sparnethd-profile", help="Deployed Modal app name.")
    parser.add_argument("--fn-name", type=str, default="profile_100_fn", help="Function name.")
    args = parser.parse_args()

    submission_file = Path("runs/sparnethd_profile_submission.json")
    git_commit = get_git_commit()

    source_ckpt = Path("runs/phase_e3_30k/best.pt")
    ckpt_sha256 = compute_file_sha256(source_ckpt) if source_ckpt.is_file() else "not_found_locally"

    # Guard against accidental double-submission
    if submission_file.is_file() and not args.force:
        try:
            prev = json.loads(submission_file.read_text(encoding="utf-8"))
            print("==================================================================")
            print(" [GUARD] A prior SPARNetHD profiling submission is already recorded!")
            print(f"  Call ID:      {prev.get('call_id')}")
            print(f"  Submitted At: {prev.get('submitted_at')}")
            print(f"  Git Commit:   {prev.get('git_commit')}")
            print("------------------------------------------------------------------")
            print(" To monitor existing call:")
            print(f"   modal call logs {prev.get('call_id')}")
            print(" To submit a new run anyway, rerun with --force.")
            print("==================================================================")
            sys.exit(0)
        except Exception:
            pass

    print("==================================================================")
    print("            Submitting SPARNetHD 100-Step Profiling to Modal      ")
    print("==================================================================")
    print(f" App Name:           {args.app_name}")
    print(f" Function:           {args.fn_name}")
    print(f" Git Commit:         {git_commit}")
    print(f" Checkpoint Source:  {source_ckpt}")
    print(f" Checkpoint SHA-256: {ckpt_sha256}")
    print(f" Target GPU:         NVIDIA A10G / A10 (24GB VRAM)")
    print(f" Target Steps:       100 steps (with 1 full val pass at step 100)")
    print(f" Timeout:            3600s (1 hour)")

    if args.dry_run:
        print("\n[DRY RUN] Parameters inspected. No call was spawned on Modal.")
        return

    import modal

    try:
        fn = modal.Function.from_name(args.app_name, args.fn_name)
    except Exception as e:
        print(f"\n[ERROR] Could not find deployed function '{args.app_name}::{args.fn_name}': {e}")
        print("Please deploy the app first via:")
        print("  modal deploy tools/modal_sparnethd_profile.py")
        sys.exit(1)

    print("\nSpawning detached call on deployed Modal function...")
    call = fn.spawn(git_commit=git_commit, force=args.force)
    now_iso = datetime.now(timezone.utc).isoformat()

    record = {
        "app_name": args.app_name,
        "function_name": args.fn_name,
        "call_id": call.object_id,
        "git_commit": git_commit,
        "checkpoint_source": str(source_ckpt),
        "checkpoint_sha256": ckpt_sha256,
        "submitted_at": now_iso,
        "timeout_seconds": 3600,
    }

    submission_file.parent.mkdir(parents=True, exist_ok=True)
    submission_file.write_text(json.dumps(record, indent=2), encoding="utf-8")

    print("\n[SPAWNED SUCCESSFULLY]")
    print(f"  Call ID:          {call.object_id}")
    print(f"  Submission File:  {submission_file}")
    print(f"  Stream live logs: modal call logs {call.object_id}")
    print(f"  Live Dashboard:   https://modal.com/apps/nghunganh110/main")
    print("==================================================================")


if __name__ == "__main__":
    main()
