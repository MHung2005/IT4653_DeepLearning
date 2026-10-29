"""Tests for checkpoint saving, restoring, and prediction equivalence."""

import torch
from face_sr.config import load_config
from face_sr.models.registry import build_model
from face_sr.train import load_checkpoint, save_checkpoint


def test_checkpoint_save_and_reload_equivalence(tmp_path):
    cfg = load_config("configs/residual_small.yaml")
    model = build_model(cfg)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)

    # Perform a dummy step to dirty optimizer state
    dummy_x = torch.rand(2, 3, 64, 64)
    out = model(dummy_x)
    loss = out.mean()
    loss.backward()
    optimizer.step()

    ckpt_file = tmp_path / "test_ckpt.pt"
    save_checkpoint(
        model=model,
        optimizer=optimizer,
        step=42,
        config=cfg,
        save_path=ckpt_file,
        seed=123,
    )

    # Instantiate fresh model
    fresh_model = build_model(cfg)
    fresh_optimizer = torch.optim.Adam(fresh_model.parameters(), lr=1e-4)

    loaded = load_checkpoint(ckpt_file, fresh_model, optimizer=fresh_optimizer)
    assert loaded["step"] == 42
    assert loaded["seed"] == 123

    # Check prediction equivalence
    test_input = torch.rand(2, 3, 64, 64)
    model.eval()
    fresh_model.eval()
    with torch.no_grad():
        pred_orig = model(test_input)
        pred_fresh = fresh_model(test_input)

    assert torch.allclose(pred_orig, pred_fresh, atol=1e-6), "Reloaded model must produce identical predictions"
