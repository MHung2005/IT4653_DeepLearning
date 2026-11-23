"""Train the PSFRGAN face parsing network on LR128 and train-split masks."""

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset

from face_sr.masked_source_pairs import MaskedFaceSourcePairs
from face_sr.psfrgan import UPSTREAM_COMMIT, make_psfr_parse
from tools.train_reconstruction import save_checkpoint


def train(args: argparse.Namespace) -> None:
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    torch.backends.cudnn.benchmark = True
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cpu" and not args.allow_cpu:
        raise RuntimeError("GPU unavailable; use --allow-cpu only for a smoke test")
    dataset = MaskedFaceSourcePairs(args.manifest, args.sources, args.source_root,
                                    args.masks_root, "train")
    model = make_psfr_parse(args.upstream).to(device)
    identity = {
        "model": "PSFR-FPN-x4",
        "model_args": {"in_size": 128, "out_size": 512, "classes": 19},
        "upstream_commit": UPSTREAM_COMMIT,
        "data": {"manifest_sha256": dataset.manifest_sha256,
                 "mask_manifest_sha256": dataset.mask_manifest_sha256},
        "seed": args.seed, "batch_size": args.batch_size, "lr": args.lr,
        "parse_weight": args.parse_weight, "image_weight": args.image_weight,
        "grad_clip": args.grad_clip, "amp_init_scale": args.amp_init_scale,
    }
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, betas=(0.9, 0.999))
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda",
                                  init_scale=args.amp_init_scale)
    checkpoint_path = args.output / "latest.pt"
    step = epoch = offset = 0
    if args.resume:
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        if checkpoint["identity"] != identity:
            raise ValueError("Checkpoint configuration or data identity differs")
        model.load_state_dict(checkpoint["model_state"])
        optimizer.load_state_dict(checkpoint["optimizer_state"])
        scaler.load_state_dict(checkpoint["scaler_state"])
        step, epoch, offset = (checkpoint[key] for key in ("step", "epoch", "offset"))
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "config.json").write_text(json.dumps(identity, indent=2) + "\n")
    started = time.monotonic()
    while step < args.max_steps:
        order = torch.randperm(len(dataset), generator=torch.Generator().manual_seed(args.seed + epoch)).tolist()
        if offset >= len(order):
            epoch, offset = epoch + 1, 0
            continue
        loader = DataLoader(Subset(dataset, order[offset:]), batch_size=args.batch_size,
                            num_workers=args.workers, pin_memory=device.type == "cuda")
        for batch in loader:
            count = batch["lr"].shape[0]
            lr = batch["lr"].to(device, non_blocking=True)
            hr = batch["hr"].to(device, non_blocking=True)
            mask = batch["mask"].to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
                logits, image = model(lr)
                if logits.shape[-2:] != (512, 512) or image.shape != hr.shape:
                    raise ValueError(f"Unexpected FPN outputs: {logits.shape}, {image.shape}")
                if not torch.isfinite(logits).all() or not torch.isfinite(image).all():
                    raise FloatingPointError(f"Non-finite FPN output at step {step + 1}")
                parse_loss = F.cross_entropy(logits, mask)
                image_loss = F.l1_loss(image, hr)
                loss = args.parse_weight * parse_loss + args.image_weight * image_loss
                if not torch.isfinite(loss):
                    raise FloatingPointError(f"Non-finite FPN loss at step {step + 1}")
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            grad_norm = torch.nn.utils.clip_grad_norm_(
                model.parameters(), args.grad_clip, error_if_nonfinite=False
            ).item()
            previous_scale = scaler.get_scale()
            scaler.step(optimizer)
            scaler.update()
            offset += count
            step += 1
            if step == 1 or step % args.log_every == 0:
                memory = torch.cuda.max_memory_allocated() / 2**30 if device.type == "cuda" else 0
                record = {"step": step, "epoch": epoch,
                          "loss": loss.item(), "parse_loss": parse_loss.item(),
                          "image_loss": image_loss.item(), "grad_norm": grad_norm,
                          "amp_scale": scaler.get_scale(),
                          "optimizer_step_skipped": scaler.get_scale() < previous_scale,
                          "seconds": round(time.monotonic() - started, 1),
                          "max_vram_gb": round(memory, 2)}
                print(json.dumps(record), flush=True)
                with (args.output / "train_log.jsonl").open("a", encoding="utf-8") as stream:
                    stream.write(json.dumps(record) + "\n")
            if step % args.save_every == 0 or step == args.max_steps:
                save_checkpoint(checkpoint_path, {
                    "identity": identity, "step": step, "epoch": epoch, "offset": offset,
                    "model_state": model.state_dict(), "optimizer_state": optimizer.state_dict(),
                    "scaler_state": scaler.state_dict(),
                })
            if step >= args.max_steps:
                break
        if offset >= len(dataset):
            epoch, offset = epoch + 1, 0
    print(f"Saved {checkpoint_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--masks-root", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, default=Path("data/manifest.csv"))
    parser.add_argument("--sources", type=Path, default=Path("data/sources.json"))
    parser.add_argument("--upstream", type=Path, help="Deprecated; model code is bundled in face_sr.models")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-steps", type=int, required=True)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--save-every", type=int, default=250)
    parser.add_argument("--log-every", type=int, default=20)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--parse-weight", type=float, default=1.0)
    parser.add_argument("--image-weight", type=float, default=1.0)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--amp-init-scale", type=float, default=1024.0)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--allow-cpu", action="store_true")
    args = parser.parse_args()
    if min(args.max_steps, args.batch_size, args.workers + 1, args.save_every,
           args.log_every) < 1 or args.grad_clip <= 0 or args.amp_init_scale <= 0:
        parser.error("steps, batch size, save/log interval, grad clip and amp-init-scale must be positive")
    train(args)


if __name__ == "__main__":
    main()
