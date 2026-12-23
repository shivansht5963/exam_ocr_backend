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
import re
import sys
import unicodedata
from pathlib import Path
from types import ModuleType
from typing import Any, Union

import numpy as np
from PIL import Image

DEFAULT_HEADER_MASK_RATIO: float = 0.0
PREPROCESSING_VERSION: str = "ml_lite_cv2_v1_nomask"
PROMPT_VERSION: str = "handwriting_ocr_v1"

STANDALONE_HANDWRITING_OCR_PROMPT: str = (
    "Transcribe ONLY the handwritten text in this image verbatim as plain text. "
    "Preserve the writer's exact spelling, capitalization, punctuation, and line breaks. "
    "Ignore any printed questions, printed form labels, headers, or page numbers. "
    "Output plain text only—do not use markdown, bullet points, code fences, tags, or commentary."
)

DEFAULT_CANDIDATE_PATHS: tuple[Path, ...] = (
    Path(__file__).resolve().parents[2] / "ML_exam_lite",
    Path(r"c:\Users\Shivansh\OneDrive\Desktop\ml_lite"),
    Path("/kaggle/working/ML_exam_lite"),
)


def _is_standalone_forced(env_path: str) -> bool:
    return env_path.strip().lower() in {"standalone", "none", "disabled", "off"}


def resolve_ml_lite_path(explicit_path: Union[str, Path, None] = None) -> Path:
    """Locate the ml_lite repository directory."""
    candidates: list[Path] = []
    if explicit_path is not None:
        candidates.append(Path(explicit_path))
    else:
        env_raw = os.environ.get("ML_LITE_PATH", "")
        if _is_standalone_forced(env_raw):
            raise FileNotFoundError("ML_LITE_PATH explicitly configured for standalone mode.")
        env_path = env_raw.strip()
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


def _standalone_order_points(pts: np.ndarray) -> np.ndarray:
    rect = np.zeros((4, 2), dtype="float32")
    s = pts.sum(axis=1)
    rect[0] = pts[np.argmin(s)]
    rect[2] = pts[np.argmax(s)]
    diff = np.diff(pts, axis=1)
    rect[1] = pts[np.argmin(diff)]
    rect[3] = pts[np.argmax(diff)]
    return rect


def _standalone_load_bgr(image_input: Union[str, Path, Image.Image, np.ndarray]) -> np.ndarray:
    import cv2

    if isinstance(image_input, (str, Path)):
        bgr = cv2.imread(str(image_input), cv2.IMREAD_COLOR)
        if bgr is None:
            raise ValueError(f"Could not read image from path: {image_input}")
        return bgr
    if isinstance(image_input, Image.Image):
        rgb = image_input.convert("RGB")
        return cv2.cvtColor(np.asarray(rgb), cv2.COLOR_RGB2BGR)
    if isinstance(image_input, np.ndarray):
        arr = image_input
        if arr.ndim == 2:
            return cv2.cvtColor(arr, cv2.COLOR_GRAY2BGR)
        if arr.shape[2] == 4:
            return cv2.cvtColor(arr, cv2.COLOR_BGRA2BGR)
        return arr.copy()
    raise TypeError(f"Unsupported image input type: {type(image_input)!r}")


def _standalone_preprocess_array(
    image_input: Union[str, Path, Image.Image, np.ndarray],
    *,
    warp: bool = True,
    deskew: bool = True,
    denoise_shadows: bool = True,
    remove_lines: bool = False,
    min_dim: int = 384,
    max_dim: int = 1024,
    header_mask_ratio: float = DEFAULT_HEADER_MASK_RATIO,
) -> np.ndarray:
    import cv2

    bgr = _standalone_load_bgr(image_input)
    h, w = bgr.shape[:2]

    if header_mask_ratio > 0.0:
        mask_h = max(0, min(h, int(round(h * float(header_mask_ratio)))))
        if mask_h > 0:
            bgr[:mask_h, :] = 255

    if warp:
        gray_w = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        blurred = cv2.GaussianBlur(gray_w, (5, 5), 0)
        edges = cv2.Canny(blurred, 50, 150)
        contours, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        contours = sorted(contours, key=cv2.contourArea, reverse=True)[:5]
        img_area = float(h * w)
        for cnt in contours:
            if cv2.contourArea(cnt) < 0.25 * img_area:
                continue
            peri = cv2.arcLength(cnt, True)
            approx = cv2.approxPolyDP(cnt, 0.02 * peri, True)
            if len(approx) == 4:
                rect = _standalone_order_points(approx.reshape(4, 2).astype("float32"))
                tl, tr, br, bl = rect
                dst_w = max(int(np.linalg.norm(tr - tl)), int(np.linalg.norm(br - bl)), 1)
                dst_h = max(int(np.linalg.norm(bl - tl)), int(np.linalg.norm(br - tr)), 1)
                dst = np.array(
                    [[0, 0], [dst_w - 1, 0], [dst_w - 1, dst_h - 1], [0, dst_h - 1]],
                    dtype="float32",
                )
                mat = cv2.getPerspectiveTransform(rect, dst)
                bgr = cv2.warpPerspective(bgr, mat, (dst_w, dst_h), borderValue=(255, 255, 255))
                break

    if deskew:
        gray_d = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        edges_d = cv2.Canny(gray_d, 50, 150, apertureSize=3)
        lines = cv2.HoughLinesP(
            edges_d,
            1,
            np.pi / 180.0,
            threshold=80,
            minLineLength=max(24, bgr.shape[1] // 6),
            maxLineGap=20,
        )
        angles: list[float] = []
        if lines is not None and len(lines) > 0:
            for x1, y1, x2, y2 in np.asarray(lines).reshape(-1, 4):
                dx = float(x2 - x1)
                dy = float(y2 - y1)
                if abs(dx) < 1e-3:
                    continue
                ang = float(np.degrees(np.arctan2(dy, dx)))
                if -15.0 <= ang <= 15.0:
                    angles.append(ang)
        if angles:
            median_angle = float(np.median(angles))
            if abs(median_angle) >= 0.4:
                dh, dw = bgr.shape[:2]
                center = (dw / 2.0, dh / 2.0)
                rot = cv2.getRotationMatrix2D(center, median_angle, 1.0)
                bgr = cv2.warpAffine(
                    bgr,
                    rot,
                    (dw, dh),
                    flags=cv2.INTER_CUBIC,
                    borderMode=cv2.BORDER_CONSTANT,
                    borderValue=(255, 255, 255),
                )

    if denoise_shadows:
        lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
        l_ch, a_ch, b_ch = cv2.split(lab)
        bg = cv2.GaussianBlur(l_ch, (0, 0), sigmaX=max(11.0, min(bgr.shape[:2]) / 20.0))
        norm_l = np.clip((l_ch.astype(np.float32) / np.maximum(bg.astype(np.float32), 1.0)) * 225.0, 0, 255).astype(
            np.uint8
        )
        clahe = cv2.createCLAHE(clipLimit=1.8, tileGridSize=(8, 8))
        l_enhanced = clahe.apply(norm_l)
        bgr = cv2.cvtColor(cv2.merge((l_enhanced, a_ch, b_ch)), cv2.COLOR_LAB2BGR)

    if remove_lines:
        gray_l = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        inv = cv2.bitwise_not(gray_l)
        k_len = max(25, bgr.shape[1] // 12)
        horiz_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (k_len, 1))
        detected = cv2.morphologyEx(inv, cv2.MORPH_OPEN, horiz_kernel)
        bgr[detected > 32] = 255

    ch, cw = bgr.shape[:2]
    max_side = max(ch, cw)
    min_side = min(ch, cw)
    scale = 1.0
    if max_side > max_dim:
        scale = float(max_dim) / float(max_side)
    elif min_side < min_dim and min_side > 0:
        scale = min(float(max_dim) / float(max_side), float(min_dim) / float(min_side))
    if abs(scale - 1.0) > 1e-3:
        new_w = max(1, int(round(cw * scale)))
        new_h = max(1, int(round(ch * scale)))
        interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_CUBIC
        bgr = cv2.resize(bgr, (new_w, new_h), interpolation=interp)

    return bgr


def _standalone_preprocess_image(
    image_input: Union[str, Path, Image.Image, np.ndarray],
    *,
    warp: bool = True,
    deskew: bool = True,
    denoise_shadows: bool = True,
    remove_lines: bool = False,
    min_dim: int = 384,
    max_dim: int = 1024,
    header_mask_ratio: float = DEFAULT_HEADER_MASK_RATIO,
) -> Image.Image:
    import cv2

    bgr = _standalone_preprocess_array(
        image_input,
        warp=warp,
        deskew=deskew,
        denoise_shadows=denoise_shadows,
        remove_lines=remove_lines,
        min_dim=min_dim,
        max_dim=max_dim,
        header_mask_ratio=header_mask_ratio,
    )
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    return Image.fromarray(rgb)


def _standalone_resize_image_for_vlm(image: Image.Image, max_pixels: int = 896 * 896) -> Image.Image:
    w, h = image.size
    if w * h > max_pixels and w > 0 and h > 0:
        scale = (float(max_pixels) / float(w * h)) ** 0.5
        w = max(28, int(round(w * scale)))
        h = max(28, int(round(h * scale)))
        return image.resize((w, h), Image.Resampling.LANCZOS)
    return image


def _standalone_normalize_ocr_text(text: str) -> str:
    norm = unicodedata.normalize("NFKC", str(text or "")).replace("\r\n", "\n").replace("\r", "\n")
    lines = [re.sub(r"[ \t]+", " ", line).strip() for line in norm.split("\n")]
    joined = "\n".join(lines).strip()
    return re.sub(r"\n{3,}", "\n\n", joined)


def _build_standalone_preprocess_module() -> ModuleType:
    mod = ModuleType("standalone_ml_lite_preprocess")
    mod.preprocess_array = _standalone_preprocess_array  # type: ignore[attr-defined]
    mod.preprocess_image = _standalone_preprocess_image  # type: ignore[attr-defined]
    return mod


def _build_standalone_ocr_utils_module() -> ModuleType:
    mod = ModuleType("standalone_ml_lite_ocr_utils")
    mod.HANDWRITING_OCR_PROMPT = STANDALONE_HANDWRITING_OCR_PROMPT  # type: ignore[attr-defined]
    mod.resize_image_for_vlm = _standalone_resize_image_for_vlm  # type: ignore[attr-defined]
    mod.normalize_ocr_text = _standalone_normalize_ocr_text  # type: ignore[attr-defined]
    return mod


def _ensure_ml_lite_on_sys_path(ml_lite_dir: Path | None = None) -> Path:
    root = resolve_ml_lite_path(ml_lite_dir)
    root_str = str(root)
    if root_str not in sys.path:
        sys.path.insert(0, root_str)
    return root


def load_preprocess_module(ml_lite_dir: Path | None = None) -> ModuleType:
    """Import external ml_lite preprocess module if present, else standalone fallback."""
    try:
        _ensure_ml_lite_on_sys_path(ml_lite_dir)
        return importlib.import_module("preprocess")
    except FileNotFoundError:
        if ml_lite_dir is not None:
            raise
        return _build_standalone_preprocess_module()


def load_ocr_utils_module(ml_lite_dir: Path | None = None) -> ModuleType:
    """Import external ml_lite ocr_utils module if present, else standalone fallback."""
    try:
        _ensure_ml_lite_on_sys_path(ml_lite_dir)
        return importlib.import_module("ocr_utils")
    except FileNotFoundError:
        if ml_lite_dir is not None:
            raise
        return _build_standalone_ocr_utils_module()


def get_handwriting_ocr_prompt() -> str:
    """Return HANDWRITING_OCR_PROMPT from ml_lite.ocr_utils or standalone fallback."""
    mod = load_ocr_utils_module()
    return str(getattr(mod, "HANDWRITING_OCR_PROMPT", STANDALONE_HANDWRITING_OCR_PROMPT))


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
