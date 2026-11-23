"""Evaluate frozen Track A ParseNet (FPN 10k) on frozen val256 benchmarks via global 19x19 confusion matrix."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader

from face_sr.degradation import runtime_versions
from face_sr.pairs import FacePairs
from face_sr.psfrgan import UPSTREAM_COMMIT as PSFRGAN_COMMIT, make_psfr_parse


NUM_CLASSES = 19
CLASS_NAMES: tuple[str, ...] = (
    "background",
    "skin",
    "nose",
    "eye_g",
    "l_eye",
    "r_eye",
    "l_brow",
    "r_brow",
    "l_ear",
    "r_ear",
    "mouth",
    "u_lip",
    "l_lip",
    "hair",
    "hat",
    "ear_r",
    "neck_l",
    "neck",
    "cloth",
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def metrics_from_confusion_matrix(cm: torch.Tensor) -> dict[str, Any]:
    """Compute pixel_accuracy, all 19 named per-class IoUs, and mIoU over union > 0."""
    if cm.shape != (NUM_CLASSES, NUM_CLASSES):
        raise ValueError(f"Expected ({NUM_CLASSES}, {NUM_CLASSES}) confusion matrix, got {tuple(cm.shape)}")
    total = int(cm.sum().item())
    if total <= 0:
        raise ValueError("Confusion matrix is empty")
    diag = cm.diag()
    row_sum = cm.sum(dim=1)
    col_sum = cm.sum(dim=0)
    unions = row_sum + col_sum - diag
    pixel_accuracy = float(diag.sum().item()) / float(total)

    per_class: list[dict[str, Any]] = []
    present_ious: list[float] = []
    for cls_idx, name in enumerate(CLASS_NAMES):
        inter = int(diag[cls_idx].item())
        uni = int(unions[cls_idx].item())
        gt_pixels = int(row_sum[cls_idx].item())
        pred_pixels = int(col_sum[cls_idx].item())
        iou = (float(inter) / float(uni)) if uni > 0 else None
        if iou is not None:
            present_ious.append(iou)
        per_class.append(
            {
                "class_id": cls_idx,
                "name": name,
                "intersection": inter,
                "union": uni,
                "gt_pixels": gt_pixels,
                "pred_pixels": pred_pixels,
                "iou": iou,
            }
        )

    return {
        "pixel_accuracy": pixel_accuracy,
        "mean_iou": sum(present_ious) / len(present_ious),
        "present_classes": len(present_ious),
        "total_pixels": total,
        "per_class_iou": per_class,
        "confusion_matrix": cm.tolist(),
    }


def _load_val_mask_map(masks_root: Path, expected_manifest_sha: str | None) -> dict[str, Path]:
    recipe = json.loads((masks_root / "recipe.json").read_text(encoding="utf-8"))
    if expected_manifest_sha and recipe["source_manifest_sha256"] != expected_manifest_sha:
        raise ValueError("Mask recipe source_manifest_sha256 mismatch")
    masks_csv = masks_root / "masks.csv"
    if recipe["mask_manifest_sha256"] != sha256_file(masks_csv):
        raise ValueError("masks.csv SHA-256 differs from masks recipe.json")
    with masks_csv.open(newline="", encoding="utf-8") as stream:
        return {
            f"{row['source']}:{row['image_id']}": masks_root / row["mask_path"]
            for row in csv.DictReader(stream)
            if row["split"] == "val"
        }


def evaluate_fpn_on_pairs(
    *,
    parse_net: torch.nn.Module,
    pairs_dir: Path,
    mask_map: dict[str, Path],
    device: torch.device,
) -> dict[str, Any]:
    dataset = FacePairs(pairs_dir, "val")
    if len(dataset) != 256:
        raise ValueError(f"Expected 256 validation images in {pairs_dir}, got {len(dataset)}")

    loader = DataLoader(dataset, batch_size=1, shuffle=False, num_workers=2)
    cm = torch.zeros((NUM_CLASSES, NUM_CLASSES), dtype=torch.int64)

    with torch.inference_mode():
        for batch in loader:
            canonical_id = batch["id"][0]
            mask_path = mask_map.get(canonical_id)
            if mask_path is None:
                raise KeyError(f"Missing GT mask for {canonical_id}")
            with Image.open(mask_path) as opened:
                gt_np = np.asarray(opened.convert("L"), dtype=np.int64).copy()
            if gt_np.shape != (512, 512) or int(gt_np.min()) < 0 or int(gt_np.max()) >= NUM_CLASSES:
                raise ValueError(f"Invalid GT mask shape/values for {canonical_id}")

            lr_t = batch["lr"].to(device, non_blocking=True)
            logits, _ = parse_net(lr_t)
            pred = logits.argmax(dim=1).squeeze(0).cpu().to(torch.int64).reshape(-1)
            gt = torch.from_numpy(gt_np).reshape(-1)
            cm += torch.bincount(gt * NUM_CLASSES + pred, minlength=NUM_CLASSES * NUM_CLASSES).view(
                NUM_CLASSES, NUM_CLASSES
            )

    summary = metrics_from_confusion_matrix(cm)
    recipe = json.loads((pairs_dir / "recipe.json").read_text(encoding="utf-8"))
    summary["pairs_dir"] = str(pairs_dir)
    summary["pairs_csv_sha256"] = sha256_file(pairs_dir / "pairs.csv")
    summary["tier"] = recipe.get("forced_tier") or recipe.get("benchmark_name")
    summary["count"] = len(dataset)
    return summary


def run_diagnostic(
    *,
    fpn_checkpoint: Path,
    masks_root: Path,
    upstream: Path,
    manifest: Path,
    pairs_dirs: list[tuple[str, Path]],
    output: Path,
    allow_cpu: bool = False,
) -> dict[str, Any]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cpu" and not allow_cpu:
        raise RuntimeError("CUDA GPU required for FPN diagnostic; use --allow-cpu only in tests")

    manifest_sha = sha256_file(manifest) if manifest.is_file() else None
    mask_map = _load_val_mask_map(masks_root, manifest_sha)

    fpn_ckpt = torch.load(fpn_checkpoint, map_location="cpu", weights_only=False)
    fpn_ident = fpn_ckpt.get("identity", {})
    if fpn_ident.get("model") != "PSFR-FPN-x4" or fpn_ckpt.get("step") != 10_000:
        raise ValueError(
            f"Expected frozen PSFR-FPN-x4 step 10000, got {fpn_ident.get('model')} step {fpn_ckpt.get('step')}"
        )
    if fpn_ident.get("upstream_commit") != PSFRGAN_COMMIT:
        raise ValueError("FPN upstream_commit mismatch")

    parse_net = make_psfr_parse(upstream)
    parse_net.load_state_dict(fpn_ckpt["model_state"])
    for p in parse_net.parameters():
        p.requires_grad = False
    parse_net.to(device).eval()

    results = {}
    for label, pdir in pairs_dirs:
        results[label] = evaluate_fpn_on_pairs(
            parse_net=parse_net,
            pairs_dir=pdir,
            mask_map=mask_map,
            device=device,
        )

    payload = {
        "model": "PSFR-FPN-x4",
        "step": fpn_ckpt["step"],
        "fpn_checkpoint": str(fpn_checkpoint),
        "fpn_sha256": sha256_file(fpn_checkpoint),
        "runtime_versions": runtime_versions(),
        "class_names": list(CLASS_NAMES),
        "tiers": results,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fpn-checkpoint", type=Path, required=True)
    parser.add_argument("--masks-root", type=Path, required=True)
    parser.add_argument("--upstream", type=Path, help="Deprecated; model code is bundled in face_sr.models")
    parser.add_argument("--manifest", type=Path, default=Path("data/manifest.csv"))
    parser.add_argument("--val-mild", type=Path, required=True)
    parser.add_argument("--val-medium", type=Path, required=True)
    parser.add_argument("--val-severe", type=Path, required=True)
    parser.add_argument("--val-clean", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--allow-cpu", action="store_true")
    args = parser.parse_args()

    pairs_dirs: list[tuple[str, Path]] = []
    if args.val_clean is not None:
        pairs_dirs.append(("clean", args.val_clean))
    pairs_dirs.extend(
        [
            ("mild", args.val_mild),
            ("medium", args.val_medium),
            ("severe", args.val_severe),
        ]
    )
    out = run_diagnostic(
        fpn_checkpoint=args.fpn_checkpoint,
        masks_root=args.masks_root,
        upstream=args.upstream,
        manifest=args.manifest,
        pairs_dirs=pairs_dirs,
        output=args.output,
        allow_cpu=args.allow_cpu,
    )
    compact = {
        "step": out["step"],
        "tiers": {
            k: {
                "pixel_accuracy": v["pixel_accuracy"],
                "mean_iou": v["mean_iou"],
                "present_classes": v["present_classes"],
            }
            for k, v in out["tiers"].items()
        },
    }
    print(json.dumps(compact, indent=2))


if __name__ == "__main__":
    main()
