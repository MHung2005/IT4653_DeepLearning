"""Pytest configuration and shared fixtures."""

import sys
from pathlib import Path
import pytest
import torch

# Ensure repository root is on sys.path
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from face_sr.seed import seed_everything


@pytest.fixture(autouse=True)
def set_seed():
    """Ensure determinism across tests."""
    seed_everything(42)

