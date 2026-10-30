"""Reproducible random seeding and environment reporting."""

import os
import random
import subprocess
import sys
from typing import Any, Dict, Optional

import numpy as np
import PIL
import torch
import torchvision


def seed_everything(seed: int = 42) -> None:
    """Set random seeds across Python, NumPy, and PyTorch for determinism."""
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def get_git_commit_hash() -> Optional[str]:
    """Retrieve the Git commit hash from FACE_SR_GIT_COMMIT env or via git command."""
    env_commit = os.environ.get("FACE_SR_GIT_COMMIT", "").strip()
    if env_commit and len(env_commit) == 40 and all(c in "0123456789abcdefABCDEF" for c in env_commit):
        return env_commit.lower()

    try:
        commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL
        ).decode("ascii").strip()
        return commit
    except Exception:
        return None


def get_environment_report() -> Dict[str, Any]:
    """Return dictionary of versions and hardware environment metadata."""
    cuda_avail = torch.cuda.is_available()
    device_name = torch.cuda.get_device_name(0) if cuda_avail else "CPU"
    return {
        "python_version": sys.version.split()[0],
        "torch_version": torch.__version__,
        "torchvision_version": torchvision.__version__,
        "pillow_version": PIL.__version__,
        "cuda_available": cuda_avail,
        "cuda_device_name": device_name,
        "git_commit": get_git_commit_hash(),
        "implementation_plan_version": "2.0",
    }
