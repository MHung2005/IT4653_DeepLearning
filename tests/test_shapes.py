"""Tests for dataset tensor shapes and range constraints."""

import torch
from face_sr.data.dataset import FaceSRDataset
from face_sr.data.fixtures import get_all_fixture_images


def test_fixture_shapes_and_ranges():
    fixtures = get_all_fixture_images(size=256)
    assert len(fixtures) == 8
    for name, tensor in fixtures:
        assert tensor.shape == (3, 256, 256), f"Bad shape for {name}: {tensor.shape}"
        assert tensor.dtype == torch.float32
        assert 0.0 <= tensor.min() and tensor.max() <= 1.0


def test_dataset_synthetic_shapes():
    dataset = FaceSRDataset(synthetic=True, synthetic_num_images=8, split="train")
    assert len(dataset) == 8
    for i in range(len(dataset)):
        sample = dataset[i]
        assert "lr" in sample and "hr" in sample and "image_id" in sample
        assert sample["lr"].shape == (3, 64, 64)
        assert sample["hr"].shape == (3, 256, 256)
        assert 0.0 <= sample["lr"].min() and sample["lr"].max() <= 1.0
        assert 0.0 <= sample["hr"].min() and sample["hr"].max() <= 1.0
