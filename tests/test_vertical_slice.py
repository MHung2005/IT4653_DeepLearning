"""Tests for vertical slice integration."""

import pytest
import torch
from torch.utils.data import DataLoader
from face_sr.config import load_config
from face_sr.data.dataset import FaceSRDataset
from face_sr.losses import L1Loss
from face_sr.metrics import calculate_psnr
from face_sr.models.registry import build_model
from face_sr.train import train_steps


def test_fast_vertical_slice_one_step():
    """Fast 1-step verification that fits in the default fast pytest suite."""
    cfg = load_config("configs/residual_small.yaml")
    model = build_model(cfg)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    criterion = L1Loss()

    dataset = FaceSRDataset(synthetic=True, synthetic_num_images=4)
    loader = DataLoader(dataset, batch_size=2)

    res = train_steps(
        model=model,
        train_loader=loader,
        optimizer=optimizer,
        criterion=criterion,
        total_steps=1,
        device=torch.device("cpu"),
        config=cfg,
    )
    assert res["final_step"] == 1

    # Check PSNR on sample
    model.eval()
    with torch.no_grad():
        sample = dataset[0]
        lr = sample["lr"].unsqueeze(0)
        hr = sample["hr"].unsqueeze(0)
        sr = model(lr)
        psnr, _ = calculate_psnr(sr, hr, crop_border=4)
        assert isinstance(psnr, float)
        assert psnr > 0.0


@pytest.mark.slow
def test_slow_overfit_vertical_slice():
    """Longer integration test (50 steps) verifying loss decreases meaningfully."""
    cfg = load_config("configs/residual_small.yaml")
    model = build_model(cfg)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    criterion = L1Loss()

    dataset = FaceSRDataset(synthetic=True, synthetic_num_images=4)
    loader = DataLoader(dataset, batch_size=2)

    res = train_steps(
        model=model,
        train_loader=loader,
        optimizer=optimizer,
        criterion=criterion,
        total_steps=50,
        device=torch.device("cpu"),
        config=cfg,
    )
    assert res["final_loss"] < res["initial_loss"]

