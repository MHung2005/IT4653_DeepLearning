"""Pytest configuration and shared fixtures."""

import pytest
import torch
from face_sr.seed import seed_everything


@pytest.fixture(autouse=True)
def set_seed():
    """Ensure determinism across tests."""
    seed_everything(42)
