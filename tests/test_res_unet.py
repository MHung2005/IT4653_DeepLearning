"""Tests for FaceResUNet (pre-upsampling residual U-Net with global bicubic skip)."""

from pathlib import Path

import pytest
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from face_sr.checkpoints import load_checkpoint, save_checkpoint
from face_sr.config import load_config, validate_config
from face_sr.data.dataset import FaceSRDataset
from face_sr.data.degrade import bicubic_upsample
from face_sr.ema import ModelEMA
from face_sr.losses import L1Loss
from face_sr.models import FaceResUNet
from face_sr.models.registry import build_model, count_trainable_parameters
from face_sr.train import train_steps

TINY_CONFIG = "configs/face_res_unet_tiny.yaml"
PROD_CONFIG = "configs/face_res_unet.yaml"


def tiny_model(**overrides) -> FaceResUNet:
    kwargs = dict(base_channels=8, channel_mults=(1, 2, 4, 4), num_blocks=1, bottleneck_blocks=1)
    kwargs.update(overrides)
    return FaceResUNet(**kwargs)


@pytest.mark.parametrize("lr_size,hr_size", [(64, 256), (128, 512)])
def test_forward_shape(lr_size, hr_size):
    model = tiny_model()
    with torch.no_grad():
        out = model(torch.rand(2, 3, lr_size, lr_size))
    assert out.shape == (2, 3, hr_size, hr_size)


def test_bottleneck_resolution_is_32_for_64_input():
    model = tiny_model()
    seen = {}

    def record(_module, _inputs, out):
        seen["shape"] = out.shape  # return None so the output is not replaced

    model.bottleneck.register_forward_hook(record)
    with torch.no_grad():
        model(torch.rand(1, 3, 64, 64))
    assert seen["shape"][-2:] == (32, 32)


def test_non_divisible_input_is_padded_and_cropped():
    # 63 * 4 = 252 is not divisible by 2**3 = 8.
    model = tiny_model()
    with torch.no_grad():
        out = model(torch.rand(1, 3, 63, 63))
    assert out.shape == (1, 3, 252, 252)


def test_zero_init_tail_outputs_exact_bicubic():
    model = tiny_model(zero_init_tail=True)
    x = torch.rand(2, 3, 64, 64)
    with torch.no_grad():
        out = model(x)
    assert torch.equal(out, bicubic_upsample(x, hr_size=256))


def test_output_is_residual_plus_bicubic_and_unclamped():
    # Zero tail weights + bias 2.0 => residual is exactly 2.0 everywhere.
    model = tiny_model(zero_init_tail=True)
    with torch.no_grad():
        model.tail.bias.fill_(2.0)
        x = torch.rand(1, 3, 64, 64)
        out = model(x)
    assert out.min() > 1.0, "forward pass must not clamp the output"
    assert torch.allclose(out, bicubic_upsample(x, 256) + 2.0)


def test_no_batchnorm_layers():
    for norm in ("none", "groupnorm"):
        model = tiny_model(norm=norm, num_groups=4)
        assert not any(isinstance(m, nn.modules.batchnorm._BatchNorm) for m in model.modules())
    gn_model = tiny_model(norm="groupnorm", num_groups=4)
    assert any(isinstance(m, nn.GroupNorm) for m in gn_model.modules())


@pytest.mark.parametrize("skip_mode", ["concat", "add"])
@pytest.mark.parametrize("upsample", ["pixelshuffle", "bilinear", "transpose"])
def test_variants_forward_and_gradient_flow(skip_mode, upsample):
    model = tiny_model(skip_mode=skip_mode, upsample=upsample, norm="groupnorm", num_groups=4)
    lr, hr = torch.rand(2, 3, 64, 64), torch.rand(2, 3, 256, 256)
    loss = L1Loss()(model(lr), hr)
    loss.backward()
    for name, param in model.named_parameters():
        assert param.grad is not None, f"No gradient for {name}"
        assert torch.isfinite(param.grad).all(), f"Non-finite gradient for {name}"
        assert torch.count_nonzero(param.grad) > 0, f"Zero gradient for {name}"


def test_zero_init_tail_unblocks_after_one_step():
    """With a zero tail only the tail gets gradient at step 0; after one step everything learns."""
    model = tiny_model(zero_init_tail=True)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    lr, hr = torch.rand(2, 3, 64, 64), torch.rand(2, 3, 256, 256)
    criterion = L1Loss()

    criterion(model(lr), hr).backward()
    assert torch.count_nonzero(model.tail.weight.grad) > 0
    assert torch.count_nonzero(model.head.weight.grad) == 0
    optimizer.step()
    optimizer.zero_grad()

    criterion(model(lr), hr).backward()
    assert torch.count_nonzero(model.head.weight.grad) > 0


def test_registry_builds_from_yaml_and_dict():
    tiny = build_model(load_config(TINY_CONFIG))
    assert isinstance(tiny, FaceResUNet)
    assert tiny.channels == [8, 16, 32, 32]

    model = build_model({"model": {"name": "face_res_unet", "base_channels": 16, "channel_mults": [1, 2, 2],
                                   "skip_mode": "add", "upsample": "bilinear"}})
    assert isinstance(model, FaceResUNet)
    assert model.channels == [16, 32, 32]
    assert model.skip_mode == "add" and model.upsample_mode == "bilinear"


@pytest.mark.parametrize("config_path", [TINY_CONFIG, PROD_CONFIG])
def test_config_parameter_budget(config_path):
    cfg = load_config(config_path)
    validate_config(cfg)
    params = count_trainable_parameters(build_model(cfg))
    assert params <= cfg["model"]["target_max_trainable_parameters"]


def test_production_config_parameter_count():
    # Pinned so silent architecture changes are caught (between the 0.44M CNNs and 11.9M SwinIR).
    assert count_trainable_parameters(build_model(load_config(PROD_CONFIG))) == 3_384_707


@pytest.mark.parametrize(
    "override",
    [
        {"norm": "batchnorm"},
        {"skip_mode": "sum"},
        {"upsample": "nearest"},
        {"channel_mults": [1]},
        {"channel_mults": [1, 0, 2]},
        {"base_channels": 0},
        {"norm": "groupnorm", "num_groups": 3},
        {"num_blocks": -1},
    ],
)
def test_validate_config_rejects_bad_values(override):
    cfg = load_config(TINY_CONFIG)
    cfg["model"].update(override)
    with pytest.raises(ValueError):
        validate_config(cfg)


def test_checkpoint_strict_reload_with_ema(tmp_path: Path):
    cfg = load_config(TINY_CONFIG)
    model = build_model(cfg)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    ema = ModelEMA(model, decay=0.9)
    # Make weights non-trivial so EMA and raw differ.
    L1Loss()(model(torch.rand(1, 3, 64, 64)), torch.rand(1, 3, 256, 256)).backward()
    optimizer.step()
    ema.update(model)

    path = tmp_path / "unet.pt"
    save_checkpoint(model, optimizer, step=1, config=cfg, save_path=path, ema=ema)

    reloaded = build_model(cfg)
    load_checkpoint(path, reloaded)
    model.eval()
    reloaded.eval()
    x = torch.rand(1, 3, 64, 64)
    with torch.no_grad():
        assert torch.allclose(model(x), reloaded(x), atol=1e-7)

    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    ema_model = build_model(ckpt["config"])
    ema_model.load_state_dict(ckpt["ema_state_dict"], strict=True)


def test_quick_train_steps_with_tiny_config():
    cfg = load_config(TINY_CONFIG)
    model = build_model(cfg)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    loader = DataLoader(FaceSRDataset(synthetic=True, synthetic_num_images=4), batch_size=2)
    res = train_steps(
        model=model,
        train_loader=loader,
        optimizer=optimizer,
        criterion=L1Loss(),
        total_steps=2,
        device=torch.device("cpu"),
        config=cfg,
    )
    assert res["final_step"] == 2
    assert all(torch.isfinite(torch.tensor(loss)) for loss in res["losses"])
