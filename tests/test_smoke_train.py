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

