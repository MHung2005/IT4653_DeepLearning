"""Unit tests for FaceSwinIR model architecture and pipeline integration.

Verifies:
1. Window partitioning and reversing cycle consistency.
2. Shifted-window attention mask shapes and properties.
3. Tiny model forward pass shape (B, 3, 64, 64) -> (B, 3, 256, 256).
4. Backward pass produces finite, non-zero gradients.
5. PixelShuffle upsampling and global bicubic skip shapes and values.
6. Strict checkpoint save / reload equivalence.
7. Model registry and config factory integration.
8. Production config parameter count verification (exact 11,900,199 params).
9. Automatic reflection padding / cropping for inputs not divisible by window_size.
10. Global patch embedding LayerNorm behavior (patch_norm=True vs False) and RSTB normlessness.
11. Preservation of patch_norm through config and checkpoint reload.
12. Non-regression for legacy models (residual_small, face_attn_sr).
"""

from pathlib import Path
import pytest
import torch
import torch.nn as nn
import torchvision.transforms.functional as TF
from torchvision.transforms import InterpolationMode

from face_sr.config import load_config
from face_sr.models.registry import build_model, count_trainable_parameters
from face_sr.models.residual_sr import ResidualSmall
from face_sr.models.swinir import (
    FaceSwinIR,
    SwinTransformerBlock,
    Upsample,
    window_partition,
    window_reverse,
)


def test_window_partition_and_reverse():
    """Verify that window_partition and window_reverse faithfully invert each other."""
    # Test case 1: Standard square (2, 64, 64, 24) with window_size=8
    x1 = torch.randn(2, 64, 64, 24)
    w1 = window_partition(x1, window_size=8)
    expected_num_windows = 2 * (64 // 8) * (64 // 8)
    assert w1.shape == (expected_num_windows, 8, 8, 24)
    rec1 = window_reverse(w1, window_size=8, H=64, W=64)
    assert torch.allclose(x1, rec1, atol=1e-7)

    # Test case 2: Rectangular (3, 32, 48, 12) with window_size=8
    x2 = torch.randn(3, 32, 48, 12)
    w2 = window_partition(x2, window_size=8)
    assert w2.shape == (3 * (32 // 8) * (48 // 8), 8, 8, 12)
    rec2 = window_reverse(w2, window_size=8, H=32, W=48)
    assert torch.allclose(x2, rec2, atol=1e-7)


def test_shifted_window_attention_mask_shape():
    """Verify attention mask shape and properties for shifted window attention."""
    # H=64, W=64, window_size=8, shift_size=4
    block = SwinTransformerBlock(
        dim=24,
        input_resolution=(64, 64),
        num_heads=3,
        window_size=8,
        shift_size=4,
    )
    # nW = (64/8) * (64/8) = 64
    # window_tokens = 8 * 8 = 64
    assert block.attn_mask is not None
    assert block.attn_mask.shape == (64, 64, 64)
    # Mask values must only be 0.0 (attend) or -100.0 (masked out)
    unique_vals = torch.unique(block.attn_mask)
    assert set(unique_vals.tolist()).issubset({0.0, -100.0})

    # For standard non-shifted block (shift_size=0), mask must be None
    block_no_shift = SwinTransformerBlock(
        dim=24,
        input_resolution=(64, 64),
        num_heads=3,
        window_size=8,
        shift_size=0,
    )
    assert block_no_shift.attn_mask is None


def test_patch_norm_behavior_and_layer_presence():
    """Verify global patch embedding norm_layer behavior and RSTB norm absence."""
    embed_dim = 24
    # 1. Global PatchEmbed with patch_norm=True
    model_norm = FaceSwinIR(
        input_size=64,
        upscale=4,
        embed_dim=embed_dim,
        depths=[1, 1],
        num_heads=[3, 3],
        patch_norm=True,
    )
    assert model_norm.patch_embed.norm is not None
    assert isinstance(model_norm.patch_embed.norm, nn.LayerNorm)
    assert model_norm.patch_embed.norm.normalized_shape == (embed_dim,)
    assert hasattr(model_norm, "pos_drop")
    assert isinstance(model_norm.pos_drop, nn.Dropout)

    # Verify that inside RSTBs, patch_embed does NOT use norm (matching canonical SwinIR)
    for layer in model_norm.layers:
        assert layer.patch_embed.norm is None

    # 2. Global PatchEmbed with patch_norm=False
    model_no_norm = FaceSwinIR(
        input_size=64,
        upscale=4,
        embed_dim=embed_dim,
        depths=[1, 1],
        num_heads=[3, 3],
        patch_norm=False,
    )
    assert model_no_norm.patch_embed.norm is None

    # Parameter delta must be exactly 2 * embed_dim (weight + bias of LayerNorm)
    params_norm = count_trainable_parameters(model_norm)
    params_no_norm = count_trainable_parameters(model_no_norm)
    assert params_norm - params_no_norm == 2 * embed_dim


def test_tiny_swinir_forward_shape():
    """Verify forward shape: (B, 3, 64, 64) -> (B, 3, 256, 256)."""
    model = FaceSwinIR(
        input_size=64,
        upscale=4,
        in_channels=3,
        embed_dim=24,
        depths=[1, 1],
        num_heads=[3, 3],
        window_size=8,
        mlp_ratio=2.0,
        patch_norm=True,
        num_feat=24,
        global_bicubic_skip=True,
    )
    model.eval()
    x = torch.randn(2, 3, 64, 64)
    with torch.no_grad():
        out = model(x)
    assert out.shape == (2, 3, 256, 256)


def test_swinir_backward_finite_gradients():
    """Verify that backward pass computes finite, non-zero gradients on all parameters."""
    model = FaceSwinIR(
        input_size=64,
        upscale=4,
        in_channels=3,
        embed_dim=24,
        depths=[1, 1],
        num_heads=[3, 3],
        window_size=8,
        mlp_ratio=2.0,
        patch_norm=True,
        num_feat=24,
        global_bicubic_skip=True,
    )
    model.train()
    x = torch.randn(2, 3, 64, 64, requires_grad=True)
    target = torch.randn(2, 3, 256, 256)

    out = model(x)
    loss = torch.nn.functional.l1_loss(out, target)
    loss.backward()

    # Verify input gradient
    assert x.grad is not None
    assert torch.isfinite(x.grad).all()

    # Verify all model parameter gradients
    for name, p in model.named_parameters():
        if p.requires_grad:
            assert p.grad is not None, f"Missing gradient for {name}"
            assert torch.isfinite(p.grad).all(), f"Non-finite gradient for {name}"
            assert (p.grad.abs().sum() > 0).item(), f"Zero gradient for {name}"


def test_pixelshuffle_and_bicubic_skip_shapes():
    """Verify PixelShuffle upsampler and global bicubic skip behavior."""
    # 1. PixelShuffle Upsample module directly
    upsampler = Upsample(scale=4, num_feat=24)
    feat = torch.randn(2, 24, 64, 64)
    up_feat = upsampler(feat)
    assert up_feat.shape == (2, 24, 256, 256)

    # 2. Compare model with and without global_bicubic_skip
    m_with_skip = FaceSwinIR(
        input_size=64,
        upscale=4,
        embed_dim=24,
        depths=[1, 1],
        num_heads=[3, 3],
        patch_norm=True,
        global_bicubic_skip=True,
        num_feat=24,
    )
    m_no_skip = FaceSwinIR(
        input_size=64,
        upscale=4,
        embed_dim=24,
        depths=[1, 1],
        num_heads=[3, 3],
        patch_norm=True,
        global_bicubic_skip=False,
        num_feat=24,
    )
    # Share weights
    m_no_skip.load_state_dict(m_with_skip.state_dict())

    m_with_skip.eval()
    m_no_skip.eval()
    x = torch.rand(1, 3, 64, 64)
    with torch.no_grad():
        out_skip = m_with_skip(x)
        out_no_skip = m_no_skip(x)

    bicubic = TF.resize(x, [256, 256], interpolation=InterpolationMode.BICUBIC, antialias=True).clamp(0.0, 1.0)
    diff = out_skip - out_no_skip
    assert torch.allclose(diff, bicubic, atol=1e-6)


def test_swinir_save_and_strict_reload(tmp_path: Path):
    """Verify that FaceSwinIR can be saved and strictly reloaded with exact predictions."""
    model = FaceSwinIR(
        input_size=64,
        upscale=4,
        embed_dim=24,
        depths=[1, 1],
        num_heads=[3, 3],
        patch_norm=True,
        global_bicubic_skip=True,
        num_feat=24,
    )
    model.eval()
    x = torch.randn(1, 3, 64, 64)
    with torch.no_grad():
        out_orig = model(x)

    save_path = tmp_path / "swinir_test.pt"
    ckpt = {
        "config": {
            "model": {
                "name": "face_swinir",
                "input_size": 64,
                "upscale": 4,
                "embed_dim": 24,
                "depths": [1, 1],
                "num_heads": [3, 3],
                "patch_norm": True,
                "global_bicubic_skip": True,
                "num_feat": 24,
            }
        },
        "model_state_dict": model.state_dict(),
    }
    torch.save(ckpt, save_path)

    loaded_ckpt = torch.load(save_path, map_location="cpu", weights_only=False)
    reloaded_model = build_model(loaded_ckpt["config"])
    reloaded_model.load_state_dict(loaded_ckpt["model_state_dict"], strict=True)
    reloaded_model.eval()

    with torch.no_grad():
        out_reloaded = reloaded_model(x)

    assert torch.allclose(out_orig, out_reloaded, atol=1e-7)


def test_patch_norm_config_and_checkpoint_preservation(tmp_path: Path):
    """Verify that patch_norm=True and patch_norm=False are preserved through checkpoints."""
    for patch_norm in [True, False]:
        cfg = {
            "model": {
                "name": "face_swinir",
                "input_size": 64,
                "upscale": 4,
                "embed_dim": 24,
                "depths": [1, 1],
                "num_heads": [3, 3],
                "patch_norm": patch_norm,
                "num_feat": 24,
            }
        }
        model = build_model(cfg)
        assert model.patch_norm is patch_norm
        if patch_norm:
            assert model.patch_embed.norm is not None
        else:
            assert model.patch_embed.norm is None

        ckpt_path = tmp_path / f"ckpt_norm_{patch_norm}.pt"
        torch.save({"config": cfg, "model_state_dict": model.state_dict()}, ckpt_path)

        loaded = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        reloaded = build_model(loaded["config"])
        reloaded.load_state_dict(loaded["model_state_dict"], strict=True)
        assert reloaded.patch_norm is patch_norm


def test_registry_and_config_build():
    """Verify build_model builds FaceSwinIR from configuration files and dicts."""
    # From config file
    tiny_cfg = load_config("configs/face_swinir_tiny.yaml")
    m1 = build_model(tiny_cfg)
    assert isinstance(m1, FaceSwinIR)
    assert m1.embed_dim == 24
    assert m1.depths == [1, 1]
    assert m1.patch_norm is True

    # From direct dict
    m2 = build_model({
        "model": {
            "name": "face_swinir",
            "input_size": 64,
            "upscale": 4,
            "embed_dim": 36,
            "depths": [2, 2],
            "num_heads": [3, 3],
            "patch_norm": False,
        }
    })
    assert isinstance(m2, FaceSwinIR)
    assert m2.embed_dim == 36
    assert m2.depths == [2, 2]
    assert m2.patch_norm is False


def test_production_config_parameters():
    """Verify that production FaceSwinIR builds and reports exact 11,900,199 parameters."""
    prod_cfg = load_config("configs/face_swinir.yaml")
    model = build_model(prod_cfg)
    assert isinstance(model, FaceSwinIR)
    assert model.patch_norm is True
    assert model.patch_embed.norm is not None

    num_params = count_trainable_parameters(model)
    # Canonical SwinIR with patch_norm=True has exactly 11,900,199 parameters
    assert num_params == 11_900_199
    print(f"\n[OK] FaceSwinIR Production Parameters: {num_params:,}")


def test_swinir_target_parameter_limits():
    """Verify that actual trainable parameter counts do not exceed target_max_trainable_parameters."""
    # Production
    prod_cfg = load_config("configs/face_swinir.yaml")
    prod_model = build_model(prod_cfg)
    prod_params = count_trainable_parameters(prod_model)
    target_prod = prod_cfg["model"]["target_max_trainable_parameters"]
    assert target_prod == 12_000_000
    assert prod_params <= target_prod
    assert prod_params == 11_900_199

    # Tiny
    tiny_cfg = load_config("configs/face_swinir_tiny.yaml")
    tiny_model = build_model(tiny_cfg)
    tiny_params = count_trainable_parameters(tiny_model)
    target_tiny = tiny_cfg["model"]["target_max_trainable_parameters"]
    assert target_tiny == 100_000
    assert tiny_params <= target_tiny
    assert tiny_params == 75_009


def test_non_divisible_input_size_padding_and_cropping():
    """Verify that inputs not divisible by window_size (8) are padded and cropped to exact target."""
    model = FaceSwinIR(
        input_size=64,
        upscale=4,
        embed_dim=24,
        depths=[1, 1],
        num_heads=[3, 3],
        window_size=8,
        patch_norm=True,
        num_feat=24,
    )
    model.eval()

    # Case 1: (1, 3, 60, 60) -> output must be (1, 3, 240, 240)
    x1 = torch.randn(1, 3, 60, 60)
    with torch.no_grad():
        out1 = model(x1)
    assert out1.shape == (1, 3, 240, 240)

    # Case 2: (1, 3, 62, 58) -> output must be (1, 3, 248, 232)
    x2 = torch.randn(1, 3, 62, 58)
    with torch.no_grad():
        out2 = model(x2)
    assert out2.shape == (1, 3, 248, 232)


def test_legacy_models_no_regression():
    """Verify that legacy models (residual_small, face_attn_sr) remain completely unchanged."""
    cfg_base = {"model": {"name": "residual_small", "channels": 48, "num_blocks": 6}}
    base_model = build_model(cfg_base)
    assert isinstance(base_model, ResidualSmall)
    assert base_model.attention is False
    assert count_trainable_parameters(base_model) == 439_109

    cfg_attn = {"model": {"name": "face_attn_sr", "channels": 48, "num_blocks": 6, "attention": True}}
    attn_model = build_model(cfg_attn)
    assert isinstance(attn_model, ResidualSmall)
    assert attn_model.attention is True
    assert count_trainable_parameters(attn_model) == 441_707

    # Run forward pass through baseline
    x = torch.randn(1, 3, 64, 64)
    with torch.no_grad():
        out_base = base_model(x)
        out_attn = attn_model(x)
    assert out_base.shape == (1, 3, 256, 256)
    assert out_attn.shape == (1, 3, 256, 256)
