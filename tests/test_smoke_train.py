"""Tests for quick training step execution."""

import torch
from torch.utils.data import DataLoader
from face_sr.config import load_config
from face_sr.data.dataset import FaceSRDataset
from face_sr.losses import L1Loss
from face_sr.models.registry import build_model
from face_sr.train import train_steps


def test_quick_train_two_steps():
    cfg = load_config("configs/residual_small.yaml")
    model = build_model(cfg)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    criterion = L1Loss()

    dataset = FaceSRDataset(synthetic=True, synthetic_num_images=4)
    loader = DataLoader(dataset, batch_size=2)

    # Fast 2-step training loop on CPU
    res = train_steps(
        model=model,
        train_loader=loader,
        optimizer=optimizer,
        criterion=criterion,
        total_steps=2,
        device=torch.device("cpu"),
        config=cfg,
    )

    assert res["final_step"] == 2
    assert len(res["losses"]) == 2
    assert res["losses"][0] > 0


def test_train_cli_synthetic_smoke_subprocess(tmp_path):
    """Regression test ensuring `python -m face_sr.train --synthetic` CLI runs without error."""
    import subprocess
    import sys

    ckpt_dir = tmp_path / "cli_smoke_ckpt"
    cmd = [
        sys.executable,
        "-m",
        "face_sr.train",
        "--config",
        "configs/pilot.yaml",
        "--synthetic",
        "--steps",
        "2",
        "--val-interval",
        "1",
        "--checkpoint-interval",
        "2",
        "--checkpoint-dir",
        str(ckpt_dir),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=True)
    assert res.returncode == 0
    assert (ckpt_dir / "best.pt").is_file()
    assert (ckpt_dir / "last.pt").is_file()

    # Verify seed recorded in checkpoint matches config seed
    ckpt_data = torch.load(ckpt_dir / "best.pt", map_location="cpu", weights_only=False)
    assert ckpt_data.get("seed") == 42

