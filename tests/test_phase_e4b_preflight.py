"""Guard the frozen model choice before the final test images are opened."""

import pytest
import torch

from tools.evaluate_phase_e4b import (
    FROZEN_E3_SHA256,
    choose_visual_ids,
    validate_frozen_swinir,
)


def test_frozen_swinir_requires_exact_checkpoint_and_ema():
    checkpoint = {
        "step": 30000,
        "config": {"model": {"name": "face_swinir"}},
        "manifest_checksum": "manifest",
        "model_state_dict": {"weight": torch.tensor([1.0])},
        "ema_state_dict": {"weight": torch.tensor([2.0])},
    }
    weights = validate_frozen_swinir(checkpoint, FROZEN_E3_SHA256, "manifest")
    assert weights["weight"].item() == 2.0
    with pytest.raises(ValueError, match="SHA-256"):
        validate_frozen_swinir(checkpoint, "different", "manifest")
    with pytest.raises(ValueError, match="manifest checksum"):
        validate_frozen_swinir(checkpoint, FROZEN_E3_SHA256, "different")
    without_ema = {key: value for key, value in checkpoint.items() if key != "ema_state_dict"}
    with pytest.raises(ValueError, match="ema_state_dict"):
        validate_frozen_swinir(without_ema, FROZEN_E3_SHA256, "manifest")


def test_visual_selection_is_order_independent_and_rejects_duplicates():
    ids = [str(value) for value in range(10)]
    assert choose_visual_ids(ids, "manifest") == choose_visual_ids(ids[::-1], "manifest")
    assert len(choose_visual_ids(ids, "manifest")) == 6
    with pytest.raises(ValueError, match="duplicate"):
        choose_visual_ids(ids + [ids[0]], "manifest")
