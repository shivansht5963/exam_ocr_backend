"""Bridge to the existing ml_lite repository (preprocess.py and ocr_utils.py).

Resolves ml_lite cleanly in order:
1. $ML_LITE_PATH environment variable
2. c:\\Users\\Shivansh\\OneDrive\\Desktop\\ml_lite
3. /kaggle/working/ML_exam_lite

All preprocessing wrappers force ``header_mask_ratio=0.0`` by default so blind
header masking never clips Q1 or student answers.
"""

from __future__ import annotations

import importlib
import os
import sys
from pathlib import Path
from types import ModuleType
from typing import Any, Union

import numpy as np
from PIL import Image

DEFAULT_HEADER_MASK_RATIO: float = 0.0
PREPROCESSING_VERSION: str = "ml_lite_cv2_v1_nomask"
PROMPT_VERSION: str = "handwriting_ocr_v1"

DEFAULT_CANDIDATE_PATHS: tuple[Path, ...] = (
    Path(r"c:\Users\Shivansh\OneDrive\Desktop\ml_lite"),
    Path("/kaggle/working/ML_exam_lite"),
)


def resolve_ml_lite_path(explicit_path: Union[str, Path, None] = None) -> Path:
    """Locate the ml_lite repository directory."""
    candidates: list[Path] = []
    if explicit_path is not None:
        candidates.append(Path(explicit_path))
    env_path = os.environ.get("ML_LITE_PATH", "").strip()
    if env_path:
        candidates.append(Path(env_path))
    candidates.extend(DEFAULT_CANDIDATE_PATHS)

    for candidate in candidates:
        if candidate.is_dir() and (candidate / "preprocess.py").is_file() and (candidate / "ocr_utils.py").is_file():
            return candidate.resolve()

    searched = ", ".join(str(p) for p in candidates)
    raise FileNotFoundError(
        f"Could not locate ml_lite repository (preprocess.py & ocr_utils.py). Searched: {searched}"
    )


def _ensure_ml_lite_on_sys_path(ml_lite_dir: Path | None = None) -> Path:
    root = resolve_ml_lite_path(ml_lite_dir)
    root_str = str(root)
    if root_str not in sys.path:
        sys.path.insert(0, root_str)
    return root


def load_preprocess_module(ml_lite_dir: Path | None = None) -> ModuleType:
    """Import and return ml_lite's preprocess module."""
    _ensure_ml_lite_on_sys_path(ml_lite_dir)
    return importlib.import_module("preprocess")


def load_ocr_utils_module(ml_lite_dir: Path | None = None) -> ModuleType:
    """Import and return ml_lite's ocr_utils module."""
    _ensure_ml_lite_on_sys_path(ml_lite_dir)
    return importlib.import_module("ocr_utils")


def get_handwriting_ocr_prompt() -> str:
    """Return HANDWRITING_OCR_PROMPT from ml_lite.ocr_utils."""
    try:
        mod = load_ocr_utils_module()
        return str(mod.HANDWRITING_OCR_PROMPT)
    except FileNotFoundError:
        return (
            "Transcribe ONLY the handwritten text in this image verbatim as plain text. "
            "Preserve the writer's exact spelling, capitalization, punctuation, and line breaks. "
            "Ignore any printed questions, printed form labels, headers, or page numbers. "
            "Output plain text only—do not use markdown, bullet points, code fences, tags, or commentary."
        )


def preprocess_array(
    image_input: Union[str, Path, Image.Image, np.ndarray],
    *,
    warp: bool = True,
    deskew: bool = True,
    denoise_shadows: bool = True,
    remove_lines: bool = False,
    min_dim: int = 384,
    max_dim: int = 1024,
    header_mask_ratio: float = DEFAULT_HEADER_MASK_RATIO,
    verified_header_mask: bool = False,
) -> np.ndarray:
    """Wrap ml_lite preprocess.preprocess_array with header_mask_ratio=0.0 default."""
    effective_mask = float(header_mask_ratio)
    if not verified_header_mask and effective_mask != 0.0:
        # Enforce spec rule: blind header masking defaults to 0.0 unless explicitly verified.
        effective_mask = DEFAULT_HEADER_MASK_RATIO
    mod = load_preprocess_module()
    return mod.preprocess_array(
        image_input,
        warp=warp,
        deskew=deskew,
        denoise_shadows=denoise_shadows,
        remove_lines=remove_lines,
        min_dim=min_dim,
        max_dim=max_dim,
        header_mask_ratio=effective_mask,
    )


def preprocess_image(
    image_input: Union[str, Path, Image.Image, np.ndarray],
    *,
    warp: bool = True,
    deskew: bool = True,
    denoise_shadows: bool = True,
    remove_lines: bool = False,
    min_dim: int = 384,
    max_dim: int = 1024,
    header_mask_ratio: float = DEFAULT_HEADER_MASK_RATIO,
    verified_header_mask: bool = False,
) -> Image.Image:
    """Wrap ml_lite preprocess.preprocess_image with header_mask_ratio=0.0 default."""
    effective_mask = float(header_mask_ratio)
    if not verified_header_mask and effective_mask != 0.0:
        effective_mask = DEFAULT_HEADER_MASK_RATIO
    mod = load_preprocess_module()
    return mod.preprocess_image(
        image_input,
        warp=warp,
        deskew=deskew,
        denoise_shadows=denoise_shadows,
        remove_lines=remove_lines,
        min_dim=min_dim,
        max_dim=max_dim,
        header_mask_ratio=effective_mask,
    )


def resize_image_for_vlm(image: Image.Image, max_pixels: int = 896 * 896) -> Image.Image:
    """Wrap ml_lite ocr_utils.resize_image_for_vlm."""
    mod = load_ocr_utils_module()
    return mod.resize_image_for_vlm(image, max_pixels=max_pixels)


def normalize_ocr_text(text: str) -> str:
    """Wrap ml_lite ocr_utils.normalize_ocr_text."""
    mod = load_ocr_utils_module()
    return str(mod.normalize_ocr_text(text))


__all__ = [
    "DEFAULT_HEADER_MASK_RATIO",
    "PREPROCESSING_VERSION",
    "PROMPT_VERSION",
    "get_handwriting_ocr_prompt",
    "load_ocr_utils_module",
    "load_preprocess_module",
    "normalize_ocr_text",
    "preprocess_array",
    "preprocess_image",
    "resize_image_for_vlm",
    "resolve_ml_lite_path",
]
