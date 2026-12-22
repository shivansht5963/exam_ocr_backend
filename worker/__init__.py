"""Headless Kaggle GPU & local CPU worker package for Exam Management."""

from worker.ml_bridge import DEFAULT_HEADER_MASK_RATIO, resolve_ml_lite_path

__all__ = [
    "DEFAULT_HEADER_MASK_RATIO",
    "resolve_ml_lite_path",
]
