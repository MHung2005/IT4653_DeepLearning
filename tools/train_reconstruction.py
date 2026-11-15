"""Train face-specific generators on identical 128→512 pairs with L1 loss.

This is an architecture-controlled reconstruction stage, not a reproduction
of either paper's adversarial training recipe.
"""

import argparse
import hashlib
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import __version__ as pillow_version
from torch.utils.data import DataLoader, Subset

from face_sr.pairs import FacePairs
from face_sr.source_pairs import FaceSourcePairs
from face_sr.sparnet import UPSTREAM_COMMIT as SPARNET_COMMIT, make_sparnet
from face_sr.hifacegan import UPSTREAM_COMMIT as HIFACEGAN_COMMIT, make_hifacegan
from face_sr.psfrgan import (
    UPSTREAM_COMMIT as PSFRGAN_COMMIT,
    PSFRGANX4,
    make_psfr_generator,
    make_psfr_parse,
)


def file_sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def save_checkpoint(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


def train(args: argparse.Namespace) -> None:
    if args.max_steps < 1 or args.batch_size < 1 or args.save_every < 1:
        raise ValueError("max_steps, batch_size and save_every must be positive")
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    torch.backends.cudnn.benchmark = True
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cpu" and not args.allow_cpu:
        raise RuntimeError("GPU unavailable; use --allow-cpu only for a smoke test")
    if args.source_root is not None:
        dataset = FaceSourcePairs(args.manifest, args.sources, args.source_root)
        data_identity = {"mode": "source_on_the_fly", "manifest_sha256": dataset.manifest_sha256,
                         "source_root": str(args.source_root), "pillow_version": pillow_version}
    elif args.pairs is not None:
        dataset = FacePairs(args.pairs, "train")
        data_identity = {"mode": "frozen_pairs",
                         "pairs_sha256": file_sha(args.pairs / "pairs.csv"),
                         "recipe_sha256": file_sha(args.pairs / "recipe.json")}
    else:
        raise ValueError("Provide either --pairs or --source-root")
    fpn_identity = None
    if args.architecture == "sparnet":
        model_name = "SPARNet-x4-L1"
        model_args = {"min_ch": args.min_ch, "max_ch": args.max_ch,
                      "res_depth": args.res_depth}
        upstream = args.upstream or Path("external/Face-SPARNet")
        model = make_sparnet(upstream, **model_args).to(device)
        upstream_commit = SPARNET_COMMIT
    elif args.architecture == "hifacegan":
        model_name = "HiFaceGAN-x4-L1"
        model_args = {"ngf": args.ngf}
        upstream = args.upstream or Path("external/Face-Renovation")
        model = make_hifacegan(upstream, **model_args).to(device)
        upstream_commit = HIFACEGAN_COMMIT
    else:
        if args.fpn_checkpoint is None:
            raise ValueError("--fpn-checkpoint is required for psfrgan")
        fpn_ckpt = torch.load(args.fpn_checkpoint, map_location="cpu", weights_only=False)
        fpn_meta = fpn_ckpt["identity"]
        if fpn_meta.get("model") != "PSFR-FPN-x4":
            raise ValueError(f"Expected PSFR-FPN-x4 checkpoint, got {fpn_meta.get('model')}")
        if fpn_meta.get("upstream_commit") != PSFRGAN_COMMIT:
            raise ValueError("FPN checkpoint upstream commit differs from pinned PSFRGAN")
        if "manifest_sha256" in data_identity:
            if fpn_meta["data"].get("manifest_sha256") != data_identity["manifest_sha256"]:
                raise ValueError("FPN checkpoint was trained on a different source manifest")
        model_name = "PSFRGAN-x4-L1"
        model_args = {"max_ch": args.psfr_max_ch, "use_norm": args.psfr_norm}
        upstream = args.upstream or Path("external/PSFRGAN")
        upstream_commit = PSFRGAN_COMMIT
        parse_net = make_psfr_parse(upstream)
        parse_net.load_state_dict(fpn_ckpt["model_state"])
        generator = make_psfr_generator(upstream, **model_args)
        model = PSFRGANX4(parse_net, generator).to(device)
        fpn_identity = {
            "checkpoint_sha256": file_sha(args.fpn_checkpoint),
            "step": fpn_ckpt["step"],
        }
    identity = {
        "model": model_name,
        "model_args": model_args,
        "upstream_commit": upstream_commit,
        "data": data_identity,
        "seed": args.seed,
        "batch_size": args.batch_size,
        "lr": args.lr,
        "grad_clip": args.grad_clip,
        "amp_init_scale": args.amp_init_scale,
    }
    if fpn_identity is not None:
        identity["fpn"] = fpn_identity
    parent = None
    if args.init_checkpoint is not None:
        parent = torch.load(args.init_checkpoint, map_location="cpu", weights_only=False)
        parent_identity = parent["identity"]
        for key, expected in (("model", identity["model"]),
                              ("model_args", identity["model_args"]),
                              ("upstream_commit", identity["upstream_commit"]),
                              ("data", identity["data"])):
            if parent_identity.get(key) != expected:
                raise ValueError(f"Initialization checkpoint differs in {key}")
        identity["initialization"] = {
            "checkpoint_sha256": file_sha(args.init_checkpoint),
            "parent_step": parent["step"],
        }
    trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
    optimizer = torch.optim.Adam(trainable, lr=args.lr, betas=(0.9, 0.999))
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda",
                                  init_scale=args.amp_init_scale)
    checkpoint_path = args.output / "latest.pt"
    step = epoch = offset = 0
    if args.resume:
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        if checkpoint["identity"] != identity:
            raise ValueError("Checkpoint configuration or pair manifest differs")
        model.load_state_dict(checkpoint["model_state"])
        optimizer.load_state_dict(checkpoint["optimizer_state"])
        scaler.load_state_dict(checkpoint["scaler_state"])
        step, epoch, offset = (checkpoint[key] for key in ("step", "epoch", "offset"))
    elif parent is not None:
        model.load_state_dict(parent["model_state"])
        step, epoch, offset = (parent[key] for key in ("step", "epoch", "offset"))
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "config.json").write_text(json.dumps(identity, indent=2) + "\n")
    model.train()
    started = time.monotonic()
    loss_sum = 0.0
    loss_count = 0
    while step < args.max_steps:
        generator = torch.Generator().manual_seed(args.seed + epoch)
        order = torch.randperm(len(dataset), generator=generator).tolist()
        if offset >= len(order):
            epoch, offset = epoch + 1, 0
            continue
        loader = DataLoader(Subset(dataset, order[offset:]), batch_size=args.batch_size,
                            num_workers=args.workers, pin_memory=device.type == "cuda")
        for batch in loader:
            count = batch["lr"].shape[0]
            lr = batch["lr"].to(device, non_blocking=True)
            hr = batch["hr"].to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
                sr = model(lr)
                if sr.shape != hr.shape:
                    raise ValueError(f"Generator output {sr.shape} != HR {hr.shape}")
                if not torch.isfinite(sr).all():
                    raise FloatingPointError(f"Non-finite generator output at step {step + 1}")
                loss = F.l1_loss(sr, hr)
                if not torch.isfinite(loss):
                    raise FloatingPointError(f"Non-finite loss at step {step + 1}")
            scaler.scale(loss).backward()
            grad_norm = None
            if args.grad_clip > 0:
                scaler.unscale_(optimizer)
                grad_norm = torch.nn.utils.clip_grad_norm_(
                    trainable, args.grad_clip, error_if_nonfinite=False
                ).item()
            previous_scale = scaler.get_scale()
            scaler.step(optimizer)
            scaler.update()
            optimizer_step_skipped = scaler.get_scale() < previous_scale
            offset += count
            step += 1
            loss_sum += loss.item() * count
            loss_count += count
            if step == 1 or step % args.log_every == 0:
                elapsed = time.monotonic() - started
                memory = torch.cuda.max_memory_allocated() / 2**30 if device.type == "cuda" else 0
                record = {"step": step, "epoch": epoch, "loss_l1": loss.item(),
                          "loss_l1_mean_since_log": loss_sum / loss_count,
                          "grad_norm": grad_norm,
                          "amp_scale": scaler.get_scale(),
                          "optimizer_step_skipped": optimizer_step_skipped,
                          "seconds": round(elapsed, 1), "max_vram_gb": round(memory, 2)}
                print(json.dumps(record), flush=True)
                with (args.output / "train_log.jsonl").open("a", encoding="utf-8") as stream:
                    stream.write(json.dumps(record) + "\n")
                loss_sum = 0.0
                loss_count = 0
            if step % args.save_every == 0 or step == args.max_steps:
                save_checkpoint(checkpoint_path, {
                    "identity": identity, "step": step, "epoch": epoch, "offset": offset,
                    "model_state": model.state_dict(),
                    "optimizer_state": optimizer.state_dict(),
                    "scaler_state": scaler.state_dict(),
                })
            if step >= args.max_steps:
                break
        if offset >= len(dataset):
            epoch, offset = epoch + 1, 0
    print(f"Saved {checkpoint_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pairs", type=Path)
    parser.add_argument("--source-root", type=Path)
    parser.add_argument("--manifest", type=Path, default=Path("data/manifest.csv"))
    parser.add_argument("--sources", type=Path, default=Path("data/sources.json"))
    parser.add_argument("--architecture", choices=("sparnet", "hifacegan", "psfrgan"), default="sparnet")
    parser.add_argument("--upstream", type=Path)
    parser.add_argument("--fpn-checkpoint", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-steps", type=int, required=True)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--save-every", type=int, default=250)
    parser.add_argument("--log-every", type=int, default=20)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--min-ch", type=int, default=32)
    parser.add_argument("--max-ch", type=int, default=128)
    parser.add_argument("--res-depth", type=int, default=10)
    parser.add_argument("--ngf", type=int, default=48)
    parser.add_argument("--psfr-max-ch", type=int, default=1024)
    parser.add_argument("--psfr-norm", choices=("spectral_norm", "none"), default="spectral_norm")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--init-checkpoint", type=Path)
    parser.add_argument("--grad-clip", type=float, default=0.0)
    parser.add_argument("--amp-init-scale", type=float, default=65536.0)
    parser.add_argument("--allow-cpu", action="store_true")
    args = parser.parse_args()
    if args.resume and args.init_checkpoint is not None:
        parser.error("--resume and --init-checkpoint are mutually exclusive")
    if args.grad_clip < 0:
        parser.error("--grad-clip cannot be negative")
    if args.amp_init_scale <= 0:
        parser.error("--amp-init-scale must be positive")
    if args.log_every < 1:
        parser.error("--log-every must be positive")
    train(args)


if __name__ == "__main__":
    main()
