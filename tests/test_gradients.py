"""Tests for model forward pass, output shape, and gradient flow."""

import torch
from face_sr.config import load_config
from face_sr.losses import L1Loss
from face_sr.models.registry import build_model, count_trainable_parameters


def test_residual_small_forward_and_shapes():
    cfg = load_config("configs/residual_small.yaml")
    model = build_model(cfg)
    x = torch.rand(2, 3, 64, 64)
    y = model(x)
    assert y.shape == (2, 3, 256, 256), f"Expected [2, 3, 256, 256], got {y.shape}"


def test_residual_small_gradient_flow():
    cfg = load_config("configs/residual_small.yaml")
    model = build_model(cfg)
    criterion = L1Loss()

    lr = torch.rand(2, 3, 64, 64, requires_grad=False)
    hr = torch.rand(2, 3, 256, 256, requires_grad=False)

    sr = model(lr)
    loss = criterion(sr, hr)
    loss.backward()

    for name, param in model.named_parameters():
        if param.requires_grad:
            assert param.grad is not None, f"Gradient is None for {name}"
            assert torch.count_nonzero(param.grad) > 0, f"Zero gradient for {name}"


def test_model_parameter_count_reasonable():
    cfg = load_config("configs/residual_small.yaml")
    model = build_model(cfg)
    num_params = count_trainable_parameters(model)
    # Check that model is lightweight (< 2,000,000 parameters)
    assert 100_000 < num_params < 2_000_000, f"Parameter count {num_params} outside expected range"

