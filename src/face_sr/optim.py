"""Optimizer and learning rate scheduler implementations for Face SR."""

import math
from typing import Any, Dict, List, Optional
import torch
import torch.nn as nn


def build_optimizer(model: nn.Module, train_cfg: Dict[str, Any]) -> torch.optim.Optimizer:
    """Build optimizer from training configuration.

    Supports structured optimizer config with custom betas and weight decay,
    falling back to Adam with standard defaults for legacy configs.
    """
    lr = float(train_cfg.get("lr", 2e-4))
    opt_cfg = train_cfg.get("optimizer")

    if isinstance(opt_cfg, dict):
        opt_name = str(opt_cfg.get("name", "adam")).lower()
        betas = tuple(float(b) for b in opt_cfg.get("betas", (0.9, 0.999)))
        weight_decay = float(opt_cfg.get("weight_decay", 0.0))
    elif isinstance(opt_cfg, str):
        opt_name = opt_cfg.lower()
        betas = (0.9, 0.999)
        weight_decay = 0.0
    else:
        opt_name = "adam"
        betas = (0.9, 0.999)
        weight_decay = 0.0

    if opt_name == "adam":
        return torch.optim.Adam(
            model.parameters(),
            lr=lr,
            betas=betas,
            weight_decay=weight_decay,
        )
    elif opt_name == "adamw":
        return torch.optim.AdamW(
            model.parameters(),
            lr=lr,
            betas=betas,
            weight_decay=weight_decay,
        )
    else:
        raise ValueError(f"Unsupported optimizer name: '{opt_name}'. Supported: 'adam', 'adamw'")


class WarmupCosineScheduler:
    """Warmup + Cosine Annealing learning rate scheduler.

    At optimizer step s (1-based count of updates):
      - 1 <= s <= warmup_steps:
          lr(s) = base_lr * s / warmup_steps
      - warmup_steps < s <= total_steps:
          progress = (s - warmup_steps) / (total_steps - warmup_steps)
          lr(s) = min_lr + 0.5 * (base_lr - min_lr) * (1 + cos(pi * progress))
      - s > total_steps:
          lr(s) = min_lr
    """

    def __init__(
        self,
        optimizer: torch.optim.Optimizer,
        base_lr: float,
        total_steps: int,
        warmup_steps: int = 0,
        min_lr: float = 0.0,
        last_step: int = 0,
    ) -> None:
        if total_steps <= warmup_steps or warmup_steps < 0:
            raise ValueError(
                f"Expected total_steps > warmup_steps >= 0, "
                f"got total_steps={total_steps}, warmup_steps={warmup_steps}"
            )
        if not (0.0 <= min_lr <= base_lr):
            raise ValueError(
                f"Expected 0 <= min_lr <= base_lr, "
                f"got min_lr={min_lr}, base_lr={base_lr}"
            )

        self.optimizer = optimizer
        self.base_lr = float(base_lr)
        self.total_steps = int(total_steps)
        self.warmup_steps = int(warmup_steps)
        self.min_lr = float(min_lr)
        self.last_step = int(last_step)

        # Set initial learning rate for the upcoming step (last_step + 1)
        initial_step = self.last_step + 1 if self.last_step >= 0 else 1
        self._set_lr(self.get_lr_at_step(initial_step))

    def get_lr_at_step(self, step: int) -> float:
        """Calculate learning rate at 1-based optimizer step."""
        if step <= 0:
            if self.warmup_steps > 0:
                return self.base_lr * 1.0 / self.warmup_steps
            return self.base_lr

        if step <= self.warmup_steps:
            return self.base_lr * (step / self.warmup_steps)

        if step <= self.total_steps:
            progress = (step - self.warmup_steps) / (self.total_steps - self.warmup_steps)
            cosine_factor = 1.0 + math.cos(math.pi * progress)
            return self.min_lr + 0.5 * (self.base_lr - self.min_lr) * cosine_factor

        return self.min_lr

    def step(self, step: Optional[int] = None) -> float:
        """Advance scheduler by one step or set to specific step, updating optimizer lr."""
        if step is None:
            self.last_step += 1
        else:
            self.last_step = int(step)

        next_lr = self.get_lr_at_step(self.last_step + 1)
        self._set_lr(next_lr)
        return next_lr

    def get_last_lr(self) -> List[float]:
        """Return current learning rates across optimizer parameter groups."""
        return [group["lr"] for group in self.optimizer.param_groups]

    def _set_lr(self, lr: float) -> None:
        """Apply learning rate to all parameter groups of the optimizer."""
        for group in self.optimizer.param_groups:
            group["lr"] = lr

    def state_dict(self) -> Dict[str, Any]:
        """Serialize scheduler state for checkpointing."""
        return {
            "base_lr": self.base_lr,
            "total_steps": self.total_steps,
            "warmup_steps": self.warmup_steps,
            "min_lr": self.min_lr,
            "last_step": self.last_step,
        }

    def load_state_dict(self, state_dict: Dict[str, Any]) -> None:
        """Restore scheduler state from checkpoint and update optimizer learning rate."""
        self.base_lr = float(state_dict["base_lr"])
        self.total_steps = int(state_dict["total_steps"])
        self.warmup_steps = int(state_dict["warmup_steps"])
        self.min_lr = float(state_dict["min_lr"])
        self.last_step = int(state_dict["last_step"])
        self._set_lr(self.get_lr_at_step(self.last_step + 1))


def build_scheduler(
    optimizer: torch.optim.Optimizer,
    train_cfg: Dict[str, Any],
    base_lr: Optional[float] = None,
    last_step: int = 0,
) -> Optional[WarmupCosineScheduler]:
    """Construct scheduler instance if configured in train_cfg."""
    sched_cfg = train_cfg.get("scheduler")
    if not sched_cfg:
        return None

    sched_name = str(sched_cfg.get("name", "")).lower()
    if sched_name == "warmup_cosine":
        lr = base_lr if base_lr is not None else float(train_cfg.get("lr", 2e-4))
        total_steps = int(sched_cfg["total_steps"])
        warmup_steps = int(sched_cfg.get("warmup_steps", 0))
        min_lr = float(sched_cfg.get("min_lr", 1e-6))
        return WarmupCosineScheduler(
            optimizer=optimizer,
            base_lr=lr,
            total_steps=total_steps,
            warmup_steps=warmup_steps,
            min_lr=min_lr,
            last_step=last_step,
        )
    else:
        raise ValueError(f"Unsupported scheduler name: '{sched_name}'")
