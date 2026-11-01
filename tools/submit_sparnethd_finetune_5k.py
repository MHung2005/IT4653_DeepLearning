"""SPARNetHD 5,000-Step Fine-Tuning Submission Script for Modal.

Deploys and spawns a background training call on Modal A10G for app 'face-sr-sparnethd-finetune-5k'.
Features:
  - Resumes strictly from step 1,000 to step 5,000.
  - Verifies source checkpoint SHA-256 before spawning.
  - Double-submission guard: prevents accidental duplicate submissions unless --force is provided.
  - Detached spawn: job runs asynchronously on Modal; laptop shutdown does not cancel execution.
  - Periodic checkpointing at steps 2000, 3000, 4000, and 5000.
"""

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from typing import Optional


EXPECTED_PILOT_1K_SHA256 = "dba196c9eb25e092445feac65b54a796bfa89864f7c3b369fa583bc7e1c5edba"
EXPECTED_E3_SHA256 = "40d435e173c77643a4c16cd24c59eb57480a54323c95061934c1551716891323"


def compute_file_sha256(path: Path) -> Optional[str]:
    if not path.is_file():
        return None
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def get_git_commit() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL
        ).decode().strip()
    except Exception:
        return "unknown"


def main():
    parser = argparse.ArgumentParser(description="Submit SPARNetHD 5,000-step fine-tuning resume to Modal.")
    parser.add_argument("--force", action="store_true", help="Force submission even if a prior submission is recorded.")
    parser.add_argument("--dry-run", action="store_true", help="Inspect submission parameters without spawning on Modal.")
    parser.add_argument("--app-name", type=str, default="face-sr-sparnethd-finetune-5k", help="Deployed Modal app name.")
    parser.add_argument("--fn-name", type=str, default="finetune_5k_fn", help="Function name.")
    args = parser.parse_args()

    submission_file = Path("runs/phase_e4_finetune_5k_submission.json")
    git_commit = get_git_commit()
    source_ckpt = Path("runs/phase_e4_pilot_1k/last.pt")
    if not source_ckpt.is_file():
        source_ckpt = Path("runs/phase_e4_pilot_1k/best.pt")
    source_sha256 = compute_file_sha256(source_ckpt) if source_ckpt.is_file() else "not_found_locally"

    # Verify source pilot checkpoint locally if present
    if source_ckpt.is_file():
        if source_sha256 != EXPECTED_PILOT_1K_SHA256:
            print(f"[ERROR] Source Pilot 1k checkpoint SHA-256 mismatch!")
            print(f"  Expected: {EXPECTED_PILOT_1K_SHA256}")
            print(f"  Found:    {source_sha256}")
            sys.exit(1)

    # Guard against accidental double-submission
    if submission_file.is_file() and not args.force:
        try:
            prev = json.loads(submission_file.read_text(encoding="utf-8"))
            print("==================================================================")
            print(" [GUARD] A prior SPARNetHD 5k submission is already recorded!")
            print(f"  Call ID:      {prev.get('call_id')}")
            print(f"  Submitted At: {prev.get('submitted_at')}")
            print(f"  Git Commit:   {prev.get('git_commit')}")
            print("------------------------------------------------------------------")
            print(" To inspect call status:")
            print(f"   modal call logs {prev.get('call_id')}")
            print(" To submit a new run anyway, rerun with --force.")
            print("==================================================================")
            sys.exit(0)
        except Exception:
            pass

    print("==================================================================")
    print("      Submitting SPARNetHD 5k Fine-Tuning Resume to Modal         ")
    print("==================================================================")
    print(f" App Name:           {args.app_name}")
    print(f" Function:           {args.fn_name}")
    print(f" Git Commit:         {git_commit}")
    print(f" Checkpoint Source:  {source_ckpt}")
    print(f" Checkpoint SHA-256: {source_sha256}")
    print(f" Steps:              1,000 -> 5,000 (4,000 steps)")
    print(f" Estimated Duration: ~55–65 minutes (~50 min train + ~12 min val)")
    print(f" Estimated Cost:     ~$1.10–$1.20 (A10G @ $1.10/hour)")
    print(f" Timeout:            14400s (4 hours)")

    if args.dry_run:
        print("\n[DRY RUN] Parameters inspected. No call was spawned on Modal.")
        return

    import modal

    # Auto-deploy app if needed
    print("\n[Modal Deploy] Deploying modal_sparnethd_finetune_5k.py to ensure latest image & code...")
    deploy_cmd = [sys.executable, "-m", "modal", "deploy", "tools/modal_sparnethd_finetune_5k.py"]
    res = subprocess.run(deploy_cmd, capture_output=True, text=True)
    if res.returncode != 0:
        print(f"[ERROR] Deployment failed:\n{res.stderr}\n{res.stdout}")
        sys.exit(1)
    print("Deployment successful.")

    try:
        fn = modal.Function.from_name(args.app_name, args.fn_name)
    except Exception as e:
        print(f"\n[ERROR] Could not find deployed function '{args.app_name}::{args.fn_name}': {e}")
        sys.exit(1)

    print(f"\n[Modal Spawn] Calling {args.app_name}::{args.fn_name}.spawn(git_commit='{git_commit}', force={args.force})...")
    call = fn.spawn(git_commit=git_commit, force=args.force)
    call_id = call.object_id
    print(f"--> Spawned successfully! Call ID: {call_id}")

    submission_data = {
        "app_name": args.app_name,
        "fn_name": args.fn_name,
        "call_id": call_id,
        "git_commit": git_commit,
        "source_checkpoint": str(source_ckpt),
        "source_checkpoint_sha256": source_sha256,
        "submitted_at": datetime.now(timezone.utc).isoformat(),
        "status": "SPAWNED",
    }

    submission_file.parent.mkdir(parents=True, exist_ok=True)
    with open(submission_file, "w", encoding="utf-8") as f:
        json.dump(submission_data, f, indent=2)

    print("\n==================================================================")
    print(f" Submission recorded in: {submission_file}")
    print(f" Call ID:                {call_id}")
    print("==================================================================")


if __name__ == "__main__":
    main()
