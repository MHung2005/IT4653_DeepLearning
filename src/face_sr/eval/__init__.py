"""Evaluation utilities for Face Super-Resolution."""

from face_sr.eval.bootstrap import compute_paired_bootstrap_ci
from face_sr.eval.sample_selection import select_deterministic_validation_ids

__all__ = [
    "compute_paired_bootstrap_ci",
    "select_deterministic_validation_ids",
]
