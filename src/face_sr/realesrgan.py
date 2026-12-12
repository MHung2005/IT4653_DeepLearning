"""Tiled inference with the Real-ESRGAN x4plus weights and BasicSR RRDBNet layout."""

from pathlib import Path
from threading import Lock

import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.nn import functional as F


DEFAULT_REALESRGAN_MODEL = Path("runs/demo_models/RealESRGAN_x4plus.pth")
SCALE = 4
TILE_SIZE = 192
TILE_PADDING = 24


class _DenseBlock(nn.Module):
    def __init__(self):
        super().__init__()
        for index in range(1, 6):
            channels = 32 if index < 5 else 64
            setattr(self, f"conv{index}", nn.Conv2d(64 + (index - 1) * 32, channels, 3, padding=1))

    def forward(self, image):
        features = [image]
        for conv in (self.conv1, self.conv2, self.conv3, self.conv4):
            features.append(F.leaky_relu(conv(torch.cat(features, dim=1)), 0.2))
        return image + 0.2 * self.conv5(torch.cat(features, dim=1))


class _RRDB(nn.Module):
    def __init__(self):
        super().__init__()
        self.rdb1, self.rdb2, self.rdb3 = _DenseBlock(), _DenseBlock(), _DenseBlock()

    def forward(self, image):
        return image + 0.2 * self.rdb3(self.rdb2(self.rdb1(image)))


class _RRDBNetX4(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv_first = nn.Conv2d(3, 64, 3, padding=1)
        self.body = nn.Sequential(*(_RRDB() for _ in range(23)))
        self.conv_body = nn.Conv2d(64, 64, 3, padding=1)
        self.conv_up1 = nn.Conv2d(64, 64, 3, padding=1)
        self.conv_up2 = nn.Conv2d(64, 64, 3, padding=1)
        self.conv_hr = nn.Conv2d(64, 64, 3, padding=1)
        self.conv_last = nn.Conv2d(64, 3, 3, padding=1)

    def forward(self, image):
        features = self.conv_first(image)
        features = features + self.conv_body(self.body(features))
        for conv in (self.conv_up1, self.conv_up2):
            features = F.leaky_relu(conv(F.interpolate(features, scale_factor=2, mode="nearest")), 0.2)
        return self.conv_last(F.leaky_relu(self.conv_hr(features), 0.2))


class RealESRGANUpscaler:
    """Load official EMA weights on first use and bound the GPU memory per tile."""

    def __init__(self, checkpoint: Path, device: torch.device):
        self.checkpoint = checkpoint
        self.device = device
        self.dtype = torch.float16 if device.type == "cuda" else torch.float32
        self._model = None
        self._load_lock = Lock()

    @property
    def available(self) -> bool:
        return self.checkpoint.is_file()

    def _get_model(self) -> nn.Module:
        with self._load_lock:
            if self._model is None:
                model = _RRDBNetX4()
                checkpoint = torch.load(self.checkpoint, map_location="cpu", weights_only=True)
                model.load_state_dict(checkpoint["params_ema"], strict=True)
                self._model = model.to(device=self.device, dtype=self.dtype).eval()
            return self._model

    @torch.inference_mode()
    def upscale(self, image: Image.Image) -> Image.Image:
        model = self._get_model()
        pixels = np.asarray(image.convert("RGB"))
        height, width = pixels.shape[:2]
        result = np.empty((height * SCALE, width * SCALE, 3), dtype=np.uint8)

        for top in range(0, height, TILE_SIZE):
            bottom = min(top + TILE_SIZE, height)
            padded_top, padded_bottom = max(0, top - TILE_PADDING), min(height, bottom + TILE_PADDING)
            for left in range(0, width, TILE_SIZE):
                right = min(left + TILE_SIZE, width)
                padded_left, padded_right = max(0, left - TILE_PADDING), min(width, right + TILE_PADDING)
                patch = pixels[padded_top:padded_bottom, padded_left:padded_right]
                patch = np.ascontiguousarray(patch.transpose(2, 0, 1))
                inputs = torch.from_numpy(patch).to(device=self.device, dtype=self.dtype).unsqueeze(0) / 255
                restored = model(inputs)[0]
                tile = restored[
                    :, (top - padded_top) * SCALE:(bottom - padded_top) * SCALE,
                    (left - padded_left) * SCALE:(right - padded_left) * SCALE,
                ]
                result[top * SCALE:bottom * SCALE, left * SCALE:right * SCALE] = (
                    tile.permute(1, 2, 0).float().clamp(0, 1).mul(255).round().byte().cpu().numpy()
                )
        return Image.fromarray(result)
