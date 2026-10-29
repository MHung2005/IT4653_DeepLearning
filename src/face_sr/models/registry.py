"""Model factory and registry."""

from typing import Any, Dict
import torch.nn as nn
from face_sr.models.residual_sr import ResidualSmall


def count_trainable_parameters(model: nn.Module) -> int:
    """Return total number of trainable parameters."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def build_model(config: Dict[str, Any]) -> nn.Module:
    """Construct model according to configuration."""
    model_cfg = config.get("model", {})
    name = model_cfg.get("name", "residual_small")
    channels = model_cfg.get("channels", 48)
    num_blocks = model_cfg.get("num_blocks", 6)
    residual_scale = model_cfg.get("residual_scale", 1.0)

    if name == "residual_small":
        return ResidualSmall(
            in_channels=3,
            out_channels=3,
            channels=channels,
            num_blocks=num_blocks,
            residual_scale=residual_scale,
        )
    else:
        raise ValueError(
            f"Unsupported model architecture '{name}' for Phase 0–3. Attention models are deferred to Phase 4."
        )

