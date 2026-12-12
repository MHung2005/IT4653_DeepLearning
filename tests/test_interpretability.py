"""Tests for face_sr.interpret: hook capture, cleanup, token reshape and window-attention mapping."""

import pytest
import torch
import torch.nn as nn

from face_sr.config import load_config
from face_sr.interpret import (
    attention_mask_layer_names,
    capture_activation_stats,
    capture_activations,
    capture_window_attention,
    count_forward_hooks,
    feature_layer_specs,
    nonlinearity_layer_names,
    swin_attention_specs,
    tokens_to_map,
)
from face_sr.interpret.stats import (
    attention_entropy,
    attention_mean_distance,
    channel_rms,
    high_frequency_ratio,
    query_attention_map,
    tensor_stats,
    top_k_channels,
)
from face_sr.models.registry import build_model
from face_sr.models.swinir import FaceSwinIR, PatchUnEmbed, window_partition


def residual_small():
    return build_model(load_config("configs/residual_small.yaml")).eval()


def attn_sr():
    return build_model(load_config("configs/face_attn_sr.yaml")).eval()


def tiny_swin(depth: int = 2):
    return FaceSwinIR(input_size=64, embed_dim=24, depths=[depth, depth], num_heads=[3, 3], num_feat=24).eval()


def tiny_unet():
    return build_model(load_config("configs/face_res_unet_tiny.yaml")).eval()


EXPECTED_SHAPES = {
    "residual_small": (residual_small, {
        "head": (1, 48, 64, 64), "body.0": (1, 48, 64, 64), "body.5": (1, 48, 64, 64),
        "upsample1": (1, 48, 128, 128), "upsample2": (1, 48, 256, 256), "tail": (1, 3, 256, 256),
    }),
    "face_swinir": (tiny_swin, {
        "conv_first": (1, 24, 64, 64), "layers.0": (1, 24, 64, 64), "layers.1": (1, 24, 64, 64),
        "conv_after_body": (1, 24, 64, 64), "upsample.1": (1, 24, 128, 128), "upsample.3": (1, 24, 256, 256),
        "conv_last": (1, 3, 256, 256),
    }),
    "face_res_unet": (tiny_unet, {
        "head": (1, 8, 256, 256), "encoders.0": (1, 8, 256, 256), "downs.0": (1, 16, 128, 128),
        "downs.2": (1, 32, 32, 32), "bottleneck": (1, 32, 32, 32), "decoders.0": (1, 32, 64, 64),
        "decoders.2": (1, 8, 256, 256), "tail": (1, 3, 256, 256),
    }),
}


@pytest.mark.parametrize("family", list(EXPECTED_SHAPES))
def test_feature_specs_capture_expected_shapes(family):
    factory, expected = EXPECTED_SHAPES[family]
    model = factory()
    names = [s.name for s in feature_layer_specs(model)]
    assert set(expected) <= set(names)
    with torch.no_grad(), capture_activations(model, names) as feats:
        model(torch.rand(1, 3, 64, 64))
    for name, shape in expected.items():
        assert tuple(feats[name].shape) == shape, name
    assert list(feats) == names, "capture order should follow forward execution order"
    assert count_forward_hooks(model) == 0


def test_hooks_do_not_change_output_and_are_removed():
    model = tiny_swin()
    x = torch.rand(1, 3, 64, 64)
    with torch.no_grad():
        ref = model(x)
        names = [s.name for s in feature_layer_specs(model)] + nonlinearity_layer_names(model)
        with capture_activations(model, names):
            assert count_forward_hooks(model) == len(names)
            out = model(x)
    assert torch.equal(ref, out)
    assert count_forward_hooks(model) == 0


def test_hooks_removed_when_forward_raises():
    model = residual_small()
    with pytest.raises(AssertionError):
        with capture_activations(model, ["head", "tail"]):
            model(torch.rand(1, 1, 64, 64))  # wrong channel count -> model assert
    assert count_forward_hooks(model) == 0


def test_unknown_layer_name_fails_loudly():
    with pytest.raises(AttributeError):
        with capture_activations(residual_small(), ["does_not_exist"]):
            pass


def test_tokens_to_map_matches_patch_unembed():
    tokens = torch.randn(2, 16 * 12, 5)
    assert torch.equal(tokens_to_map(tokens, (16, 12)), PatchUnEmbed(embed_dim=5)(tokens, (16, 12)))


def test_attention_masks_of_face_attn_sr():
    model = attn_sr()
    names = attention_mask_layer_names(model)
    assert names == [f"body.{i}.sigmoid" for i in range(6)]
    with torch.no_grad(), capture_activations(model, names) as masks:
        model(torch.rand(1, 3, 64, 64))
    for m in masks.values():
        assert m.shape == (1, 1, 64, 64) and 0.0 <= m.min() and m.max() <= 1.0
    assert attention_mask_layer_names(residual_small()) == []


def test_nonlinearities_found_per_family():
    assert "body.0.relu" in nonlinearity_layer_names(residual_small())
    assert "layers.0.residual_group.blocks.0.mlp.act" in nonlinearity_layer_names(tiny_swin())
    assert "downs.0.1" in nonlinearity_layer_names(tiny_unet())


def test_window_attention_capture_shape_and_normalisation():
    model = tiny_swin(depth=2)
    specs = swin_attention_specs(model)
    assert [s.shift_size for s in specs] == [0, 4, 0, 4]
    with torch.no_grad(), capture_window_attention(model) as attn:
        model(torch.rand(2, 3, 64, 64))
    for s in specs:
        a = attn[s.name]
        assert a.shape == (2 * 64, 3, 64, 64)  # (nW * B, heads, N, N)
        assert torch.allclose(a.sum(-1), torch.ones(()), atol=1e-5)
    ent = attention_entropy(attn[specs[0].name])
    dist = attention_mean_distance(attn[specs[0].name], 8)
    assert ent.shape == (3,) and (ent <= torch.log(torch.tensor(64.0)) + 1e-4).all()
    assert dist.shape == (3,) and (dist >= 0).all()


@pytest.mark.parametrize("shift", [0, 4])
def test_query_attention_map_undoes_cyclic_shift(shift):
    """Build a fake attention whose weight on key m encodes m's original pixel; check placement."""
    h = w = 16
    ws = 8
    coords = torch.stack(torch.meshgrid(torch.arange(h), torch.arange(w), indexing="ij"), dim=-1).float()
    # Original pixel id (1-based) = y * w + x + 1, rolled the same way SwinTransformerBlock does.
    pixel_id = (coords[..., 0] * w + coords[..., 1] + 1)[None, ..., None]
    shifted = torch.roll(pixel_id, shifts=(-shift, -shift), dims=(1, 2))
    windows = window_partition(shifted, ws).reshape(-1, ws * ws)  # (nW, N) original ids per token
    n_w = windows.shape[0]
    attn = windows[:, None, None, :].expand(n_w, 1, ws * ws, ws * ws).clone()  # weight = id of key pixel

    for qy, qx in [(7, 3), (0, 0), (15, 15), (2, 13)]:
        amap = query_attention_map(attn, (qy, qx), h, w, ws, shift)[0]
        nz = amap.nonzero().tolist()
        assert len(nz) == ws * ws
        for y, x in nz:
            assert amap[y, x].item() == y * w + x + 1  # weight lands on the key's original pixel
        assert amap[qy, qx].item() == qy * w + qx + 1  # the query is inside its own window


def test_stats_helpers():
    feat = torch.zeros(4, 8, 8)
    feat[2] = 3.0
    assert top_k_channels(feat, 1).tolist() == [2]
    assert torch.allclose(channel_rms(feat), torch.tensor([0.0, 0.0, 3.0, 0.0]))
    s = tensor_stats(torch.tensor([-1.0, 0.0, 0.0, 2.0]))
    assert s["zero_frac"] == 0.5 and s["neg_frac"] == 0.25 and s["max"] == 2.0

    smooth = torch.ones(1, 32, 32) * torch.linspace(0, 1, 32)
    checker = ((torch.arange(32)[:, None] + torch.arange(32)[None, :]) % 2).float()[None]
    assert high_frequency_ratio(checker) > high_frequency_ratio(smooth)


def test_activation_stats_accumulate_over_images():
    model = residual_small()
    names = ["body.0.relu", "upsample1.2"]
    with torch.no_grad(), capture_activation_stats(model, names, sample_per_call=100) as accs:
        for _ in range(3):
            model(torch.rand(1, 3, 64, 64))
    relu = accs["body.0.relu"].summary()
    assert relu["min"] >= 0.0 and relu["neg_frac"] == 0.0
    assert relu["numel"] == 3 * 48 * 64 * 64
    assert accs["body.0.relu"].samples.numel() == 300
    assert count_forward_hooks(model) == 0
