"""Tests for Spatial Attention and Checksum verification (Milestone B)."""

import hashlib
from pathlib import Path
import pytest
import torch
from face_sr.data.manifest import compute_manifest_checksum
from face_sr.models.blocks import ResidualBlock
from face_sr.models.registry import build_model, count_trainable_parameters
from face_sr.models.residual_sr import ResidualSmall
from face_sr.train import load_checkpoint, save_checkpoint


def test_attention_and_baseline_output_shape():
    """Verify both baseline and attention models accept [2, 3, 64, 64] and return [2, 3, 256, 256]."""
    x = torch.randn(2, 3, 64, 64)

    baseline = ResidualSmall(attention=False)
    out_base = baseline(x)
    assert out_base.shape == (2, 3, 256, 256)

    attn_model = ResidualSmall(attention=True)
    out_attn = attn_model(x)
    assert out_attn.shape == (2, 3, 256, 256)


def test_parameter_counts_and_delta():
    """Verify exact parameter counts: baseline=439,109, attention=441,707, delta=2,598."""
    baseline = ResidualSmall(attention=False)
    attn_model = ResidualSmall(attention=True)

    base_params = count_trainable_parameters(baseline)
    attn_params = count_trainable_parameters(attn_model)
    delta = attn_params - base_params

    assert base_params == 439_109
    assert attn_params == 441_707
    assert delta == 2_598  # 6 blocks * (48 * 1 * 3 * 3 + 1) = 6 * 433 = 2,598 params


def test_backward_compatibility_strict_load():
    """Verify strict loading of legacy baseline weights into ResidualSmall(attention=False).

    Ensures that any checkpoint saved from Phase 0-3 baseline (which has zero attention keys)
    loads strictly without unexpected or missing key errors, completely independent of local files.
    """
    baseline = ResidualSmall(attention=False)
    state_keys = set(baseline.state_dict().keys())

    # 1. Verify exactly 36 parameter tensors in baseline and 0 attention keys
    assert len(state_keys) == 36
    assert not any("attn" in k for k in state_keys)

    # 2. Simulate legacy Phase 0-3 checkpoint state dict
    legacy_state_dict = {k: torch.randn_like(v) for k, v in baseline.state_dict().items()}

    # 3. Must load strictly into a fresh model instance with attention=False
    new_model = ResidualSmall(attention=False)
    load_res = new_model.load_state_dict(legacy_state_dict, strict=True)
    assert len(load_res.missing_keys) == 0
    assert len(load_res.unexpected_keys) == 0

    # 4. Attempting to strict-load legacy weights into attention=True model must fail
    attn_model = ResidualSmall(attention=True)
    with pytest.raises(RuntimeError):
        attn_model.load_state_dict(legacy_state_dict, strict=True)


def test_attention_gradient_flow():
    """Verify loss.backward() produces non-zero, finite gradients on all attention conv weights and biases."""
    model = ResidualSmall(attention=True)
    x = torch.randn(2, 3, 64, 64)
    target = torch.randn(2, 3, 256, 256)

    out = model(x)
    loss = torch.nn.functional.l1_loss(out, target)
    loss.backward()

    for i, block in enumerate(model.body):
        assert hasattr(block, "attn_conv")
        assert block.attn_conv.weight.grad is not None
        assert torch.isfinite(block.attn_conv.weight.grad).all()
        assert not torch.allclose(block.attn_conv.weight.grad, torch.zeros_like(block.attn_conv.weight.grad))

        assert block.attn_conv.bias.grad is not None
        assert torch.isfinite(block.attn_conv.bias.grad).all()
        assert not torch.allclose(block.attn_conv.bias.grad, torch.zeros_like(block.attn_conv.bias.grad))


def test_attention_map_shape_and_bounds():
    """Verify attention map has shape [B, 1, 64, 64] and values strictly bounded in [0, 1]."""
    block = ResidualBlock(channels=48, attention=True)
    x = torch.randn(2, 48, 64, 64)

    res = block.conv2(block.relu(block.conv1(x)))
    attn_map = block.sigmoid(block.attn_conv(res))

    assert attn_map.shape == (2, 1, 64, 64)
    assert (attn_map >= 0.0).all()
    assert (attn_map <= 1.0).all()

    # Verify through forward hook in full model
    model = ResidualSmall(channels=48, attention=True)
    captured_maps = []

    def hook_fn(module, inp, out):
        captured_maps.append(out)

    hooks = [block.sigmoid.register_forward_hook(hook_fn) for block in model.body]
    _ = model(torch.randn(2, 3, 64, 64))
    for h in hooks:
        h.remove()

    assert len(captured_maps) == 6
    for m in captured_maps:
        assert m.shape == (2, 1, 64, 64)
        assert (m >= 0.0).all() and (m <= 1.0).all()


def test_manifest_checksum_in_checkpoint(tmp_path: Path):
    """Verify compute_manifest_checksum and checkpoint manifest_checksum field."""
    # Create temporary manifest
    manifest_file = tmp_path / "test_manifest.csv"
    content = "image_id,relative_hr_path,split\n0,0.jpg,train\n1,1.jpg,val\n"
    manifest_file.write_text(content, encoding="utf-8")

    expected_sha256 = hashlib.sha256(content.encode("utf-8")).hexdigest()
    computed_sha256 = compute_manifest_checksum(manifest_file)
    assert computed_sha256 == expected_sha256

    # Save checkpoint with manifest checksum
    model = ResidualSmall(attention=False)
    optimizer = torch.optim.Adam(model.parameters())
    ckpt_path = tmp_path / "checkpoint.pt"

    save_checkpoint(
        model=model,
        optimizer=optimizer,
        step=10,
        config={"test": True},
        save_path=ckpt_path,
        manifest_checksum=computed_sha256,
    )

    loaded_ckpt = load_checkpoint(ckpt_path, model=model)
    assert loaded_ckpt.get("manifest_checksum") == expected_sha256
