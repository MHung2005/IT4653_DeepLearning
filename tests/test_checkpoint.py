"""Tests for checkpoint saving, restoring, and prediction equivalence."""

import pytest
import torch
from face_sr.config import load_config
from face_sr.models.registry import build_model
from face_sr.train import load_checkpoint, save_checkpoint


def test_failed_save_leaves_previous_checkpoint_intact(tmp_path, monkeypatch):
    model = torch.nn.Linear(2, 1)
    optimizer = torch.optim.Adam(model.parameters())
    path = tmp_path / "last.pt"
    save_checkpoint(model, optimizer, 1, {}, path)

    def interrupted_save(payload, stream):
        stream.write(b"incomplete checkpoint")
        raise OSError("disk unavailable")

    with monkeypatch.context() as patch:
        patch.setattr(torch, "save", interrupted_save)
        with pytest.raises(OSError, match="disk unavailable"):
            save_checkpoint(model, optimizer, 2, {}, path)

    assert load_checkpoint(path, model)["step"] == 1
    assert list(tmp_path.iterdir()) == [path]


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

    # Take another optimizer step on both to verify optimizer state resumption
    model.train()
    fresh_model.train()
    next_input = torch.rand(2, 3, 64, 64)
    target = torch.rand(2, 3, 256, 256)

    optimizer.zero_grad()
    loss1 = torch.nn.functional.l1_loss(model(next_input), target)
    loss1.backward()
    optimizer.step()

    fresh_optimizer.zero_grad()
    loss2 = torch.nn.functional.l1_loss(fresh_model(next_input), target)
    loss2.backward()
    fresh_optimizer.step()

    assert torch.allclose(loss1, loss2, atol=1e-6)
    for p1, p2 in zip(model.parameters(), fresh_model.parameters()):
        assert torch.allclose(p1, p2, atol=1e-6), "Parameters diverged after resumed optimizer step"

