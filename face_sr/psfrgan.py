"""Project x4 adapter for the pinned official PSFRGAN architecture.

The upstream files are hash-checked before use and loaded under temporary
module shims so importing ParseNet and PSFRGenerator does not require the
upstream repository's unused OpenCV, scikit-image, or torchvision utilities
or collide with other upstream `models` packages.
"""

import hashlib
import importlib.util
import sys
import types
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F


UPSTREAM_COMMIT = "ab853cdc4957abe254f2b8831cb7b01aed2f68d8"
UPSTREAM_SHA256 = {
    "models/networks.py": "15d333d0061334eeecfa6dfa6057be6323d344d2f935e89122ec6f49713bbf41",
    "models/blocks.py": "e802a497cdc1a95ad8aa4e89800b12e99280ee051624cfd15c6cc9d63ec17a59",
    "models/psfrnet.py": "865365f38a181b83560076d3d1dd9d6b2e50de517ee496307d2e34a8c23f6801",
}


def _prepare_upstream(upstream: str | Path) -> Path:
    root = Path(upstream).resolve()
    for name, expected in UPSTREAM_SHA256.items():
        source = root / name
        if not source.is_file():
            raise FileNotFoundError(f"PSFRGAN upstream missing at {root}")
        if hashlib.sha256(source.read_bytes()).hexdigest() != expected:
            raise ValueError(f"PSFRGAN upstream file differs from pinned version: {source}")
    return root


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load PSFRGAN module {name} from {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _load_upstream_psfr(root: Path):
    keys = (
        "models",
        "models.blocks",
        "models.psfrnet",
        "models.loss",
        "models.networks",
        "utils",
        "utils.utils",
    )
    saved = {key: sys.modules.get(key) for key in keys}
    try:
        models_pkg = types.ModuleType("models")
        models_pkg.__path__ = [str(root / "models")]
        sys.modules["models"] = models_pkg

        blocks = _load_module("models.blocks", root / "models/blocks.py")
        psfrnet = _load_module("models.psfrnet", root / "models/psfrnet.py")

        utils_pkg = types.ModuleType("utils")
        utils_sub = types.ModuleType("utils.utils")
        utils_pkg.utils = utils_sub
        sys.modules["utils"] = utils_pkg
        sys.modules["utils.utils"] = utils_sub

        loss_stub = types.ModuleType("models.loss")
        loss_stub.PCPFeat = object
        sys.modules["models.loss"] = loss_stub

        networks = _load_module("models.networks", root / "models/networks.py")
        return blocks, psfrnet, networks
    finally:
        for key, value in saved.items():
            if value is None:
                sys.modules.pop(key, None)
            else:
                sys.modules[key] = value


def make_psfr_parse(upstream: str | Path) -> nn.Module:
    root = _prepare_upstream(upstream)
    _, _, networks = _load_upstream_psfr(root)
    return networks.ParseNet(
        in_size=128,
        out_size=512,
        min_feat_size=16,
        base_ch=64,
        parsing_ch=19,
        res_depth=10,
        relu_type="LeakyReLU",
        norm_type="bn",
        ch_range=[32, 256],
    )


def make_psfr_generator(
    upstream: str | Path, *, max_ch: int = 1024, use_norm: str = "spectral_norm"
) -> nn.Module:
    root = _prepare_upstream(upstream)
    _, psfrnet, networks = _load_upstream_psfr(root)
    net = psfrnet.PSFRGenerator(
        3,
        3,
        in_size=512,
        out_size=512,
        min_feat_size=16,
        relu_type="LeakyReLU",
        parse_ch=19,
        ch_range=[32, max_ch],
        norm_type="spade",
    )
    networks.apply_norm(net, use_norm)
    return net


class PSFRGANX4(nn.Module):
    """Project x4 adapter running frozen FPN on LR128 and SPADE generator on 512."""

    def __init__(self, parse_net: nn.Module, generator: nn.Module):
        super().__init__()
        self.parse_net = parse_net
        self.generator = generator
        for parameter in self.parse_net.parameters():
            parameter.requires_grad = False
        self.parse_net.eval()

    def train(self, mode: bool = True):
        super().train(mode)
        self.parse_net.eval()
        return self

    def forward(self, lr: torch.Tensor) -> torch.Tensor:
        if lr.shape[-2:] != (128, 128):
            raise ValueError(f"Expected LR 128×128, got {lr.shape[-2:]}")
        with torch.no_grad():
            logits, _ = self.parse_net(lr)
            labels = logits.argmax(dim=1)
            parsing = F.one_hot(labels, num_classes=19).permute(0, 3, 1, 2).float()
        upsampled = F.interpolate(
            lr, size=(512, 512), mode="bicubic", align_corners=False
        ).clamp(-1, 1)
        return self.generator(upsampled, parsing)
