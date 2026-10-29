"""Deterministic structured fixture HR images for verification and vertical slice."""

import math
from pathlib import Path
from typing import Dict, List, Tuple
import torch
import torchvision.transforms.functional as TF
from PIL import Image


FIXTURE_NAMES = [
    "horizontal_gradient",
    "vertical_gradient",
    "checkerboard",
    "colored_rectangles",
    "circle",
    "diagonals",
    "smooth_color_fields",
    "mixed_shapes",
]


def create_fixture_image(pattern_name: str, size: int = 256) -> torch.Tensor:
    """Generate a single deterministic structured HR pattern tensor [3, size, size] in [0, 1]."""
    y_coords, x_coords = torch.meshgrid(
        torch.linspace(0, 1, size), torch.linspace(0, 1, size), indexing="ij"
    )

    if pattern_name == "horizontal_gradient":
        r = x_coords
        g = 1.0 - x_coords
        b = 0.5 + 0.5 * torch.sin(2.0 * math.pi * x_coords)
    elif pattern_name == "vertical_gradient":
        r = 1.0 - y_coords
        g = y_coords
        b = (y_coords > 0.5).float() * 0.8 + 0.1
    elif pattern_name == "checkerboard":
        block_size = size // 8
        px = (x_coords * size).long() // block_size
        py = (y_coords * size).long() // block_size
        check = ((px + py) % 2 == 0).float()
        r = check * 0.8 + (1.0 - check) * 0.2
        g = check * 0.2 + (1.0 - check) * 0.7
        b = check * 0.3 + (1.0 - check) * 0.4
    elif pattern_name == "colored_rectangles":
        r = torch.full((size, size), 0.1)
        g = torch.full((size, size), 0.1)
        b = torch.full((size, size), 0.15)
        # Rect 1
        r[32:96, 32:96] = 0.9
        g[32:96, 32:96] = 0.2
        b[32:96, 32:96] = 0.2
        # Rect 2
        r[128:220, 40:120] = 0.2
        g[128:220, 40:120] = 0.85
        b[128:220, 40:120] = 0.3
        # Rect 3
        r[60:180, 150:230] = 0.2
        g[60:180, 150:230] = 0.4
        b[60:180, 150:230] = 0.95
    elif pattern_name == "circle":
        cx, cy = 0.5, 0.5
        radius = 0.25
        dist = torch.sqrt((x_coords - cx) ** 2 + (y_coords - cy) ** 2)
        inside = (dist <= radius).float()
        r = inside * (0.95 - 0.5 * dist / radius) + (1.0 - inside) * 0.1
        g = inside * (0.8 - 0.6 * dist / radius) + (1.0 - inside) * 0.1
        b = inside * (0.1 + 0.8 * dist / radius) + (1.0 - inside) * 0.3
    elif pattern_name == "diagonals":
        diag = ((x_coords * size + y_coords * size).long() // 16) % 2
        diag_f = (diag == 0).float()
        r = diag_f * 0.85 + (1.0 - diag_f) * 0.15
        g = diag_f * 0.85 + (1.0 - diag_f) * 0.2
        b = diag_f * 0.1 + (1.0 - diag_f) * 0.7
    elif pattern_name == "smooth_color_fields":
        r = 0.5 + 0.5 * torch.sin(2.0 * math.pi * x_coords * 2.0) * torch.cos(2.0 * math.pi * y_coords * 2.0)
        g = 0.5 + 0.5 * torch.cos(2.0 * math.pi * x_coords * 3.0)
        b = 0.5 + 0.5 * torch.sin(2.0 * math.pi * y_coords * 4.0)
    elif pattern_name == "mixed_shapes":
        r = torch.full((size, size), 0.2)
        g = torch.full((size, size), 0.25)
        b = torch.full((size, size), 0.3)
        # Circle at (80, 80)
        d1 = torch.sqrt((x_coords * size - 80) ** 2 + (y_coords * size - 80) ** 2)
        c_mask = d1 < 40
        r[c_mask] = 0.9
        g[c_mask] = 0.6
        b[c_mask] = 0.1
        # Rect at (140:220, 30:110)
        r[140:220, 30:110] = 0.1
        g[140:220, 30:110] = 0.75
        b[140:220, 30:110] = 0.8
        # Bar at (100:120, 130:240)
        r[100:120, 130:240] = 0.85
        g[100:120, 130:240] = 0.15
        b[100:120, 130:240] = 0.85
    else:
        raise ValueError(f"Unknown fixture pattern name: {pattern_name}")

    img = torch.stack([r, g, b], dim=0).clamp(0.0, 1.0).float()
    return img


def get_all_fixture_images(size: int = 256) -> List[Tuple[str, torch.Tensor]]:
    """Return list of (image_id, hr_tensor) for all 8 deterministic fixtures."""
    return [(name, create_fixture_image(name, size=size)) for name in FIXTURE_NAMES]


def save_fixture_images(output_dir: Path | str, size: int = 256) -> List[Tuple[str, Path]]:
    """Save all 8 deterministic fixture images as PNGs to output_dir."""
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    saved = []
    for name, tensor in get_all_fixture_images(size=size):
        pil_img = TF.to_pil_image(tensor)
        file_path = out_path / f"{name}.png"
        pil_img.save(file_path)
        saved.append((name, file_path))
    return saved

