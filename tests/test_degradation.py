"""Tests for degradation, downsampling, and bicubic consistency."""

import torch
from face_sr.data.degrade import bicubic_upsample, track_a_degrade
from face_sr.data.fixtures import create_fixture_image


def test_track_a_determinism():
    hr = create_fixture_image("horizontal_gradient", size=256)
    lr1 = track_a_degrade(hr, lr_size=64)
    lr2 = track_a_degrade(hr, lr_size=64)
    assert torch.equal(lr1, lr2), "Track A degradation must be deterministic"
    assert lr1.shape == (3, 64, 64)
    assert 0.0 <= lr1.min() and lr1.max() <= 1.0


def test_bicubic_skip_identity():
    lr = torch.rand(2, 3, 64, 64)
    up1 = bicubic_upsample(lr, hr_size=256)
    up2 = bicubic_upsample(lr, hr_size=256)
    assert torch.equal(up1, up2), "Bicubic upsampler must produce identical results"
    assert up1.shape == (2, 3, 256, 256)

