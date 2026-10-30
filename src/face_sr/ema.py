"""Exponential Moving Average (EMA) for model weights and buffers."""

import copy
from typing import Any, Dict, Optional
import torch
import torch.nn as nn


class ModelEMA:
    """Maintains an exponential moving average (EMA) of model parameters and buffers.

    Floating point tensors:
        ema = decay * ema + (1 - decay) * online
    Non-floating buffers (e.g. integers, booleans):
        ema = online (copied directly without smoothing)

    The EMA model is permanently in eval mode with requires_grad=False.
    """

    def __init__(
        self,
        model: nn.Module,
        decay: float = 0.999,
        device: Optional[torch.device] = None,
    ) -> None:
        if not (0.0 <= decay <= 1.0):
            raise ValueError(f"EMA decay must be in [0.0, 1.0], got {decay}")
        self.decay = float(decay)
        self.ema_model = copy.deepcopy(model)
        if device is not None:
            self.ema_model.to(device)
        self.ema_model.eval()
        for p in self.ema_model.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        """Update EMA parameters and buffers from the active online model."""
        self.ema_model.eval()
        d = self.decay

        online_params = dict(model.named_parameters())
        for name, ema_param in self.ema_model.named_parameters():
            if name in online_params:
                online_p = online_params[name].detach()
                if ema_param.is_floating_point():
                    ema_param.mul_(d).add_(online_p, alpha=1.0 - d)
                else:
                    ema_param.copy_(online_p)

        online_buffers = dict(model.named_buffers())
        for name, ema_buffer in self.ema_model.named_buffers():
            if name in online_buffers:
                online_b = online_buffers[name].detach()
                if ema_buffer.is_floating_point():
                    ema_buffer.mul_(d).add_(online_b, alpha=1.0 - d)
                else:
                    ema_buffer.copy_(online_b)

    def state_dict(self) -> Dict[str, Any]:
        """Return state dictionary of the internal EMA model."""
        return self.ema_model.state_dict()

    def load_state_dict(self, state_dict: Dict[str, Any]) -> None:
        """Load state dictionary into the internal EMA model."""
        self.ema_model.load_state_dict(state_dict)
        self.ema_model.eval()
        for p in self.ema_model.parameters():
            p.requires_grad_(False)
