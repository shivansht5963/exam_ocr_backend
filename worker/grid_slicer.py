"""Deterministic 186-box OpenCV calibration grid slicer (26 upper + 26 lower + 10 digits x 3).

Aligns a photographed calibration sheet via 4 corner registration fiducials,
slices all 186 character cells deterministically without calling the VLM, and
computes ``ink_ratio``, Laplacian variance ``sharpness``, normalized
``quality_score`` in ``[0.0, 1.0]``, and ``EMPTY``/``BLURRY``/``MISALIGNED``/``MERGED`` flags.
"""

from __future__ import annotations

import string
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence, Union
from uuid import UUID

import cv2
import numpy as np
from PIL import Image

from shared.schemas import GridCellItem, GridSliceResultPayload, NormBBox
from worker.pdf_and_template import (
    DEFAULT_CANONICAL_FIDUCIALS,
    _clamp_norm_bbox,
    _load_bgr_image,
    detect_corner_fiducials,
)

GRID_SAMPLES_PER_CHAR = 3
CANONICAL_GRID_WIDTH = 1200
CANONICAL_GRID_HEIGHT = 1600

# Canonical 16 rows x 4 character groups/row x 3 sample boxes/char (= 192 slots, 186 used)
GRID_CHARS_PER_ROW = 4
GRID_ORIGIN_X = 0.08
GRID_ORIGIN_Y = 0.09
GRID_CELL_W = 0.056
GRID_CELL_H = 0.044
GRID_SAMPLE_GAP_X = 0.008
GRID_GROUP_GAP_X = 0.030
GRID_ROW_GAP_Y = 0.009

EMPTY_INK_THRESHOLD = 0.015
BLURRY_SHARPNESS_THRESHOLD = 45.0
MERGED_BORDER_INK_THRESHOLD = 0.25


def iter_canonical_characters() -> list[tuple[str, str]]:
    """Return all 62 canonical characters as (char_label, char_category)."""
    chars: list[tuple[str, str]] = []
    for ch in string.ascii_uppercase:
        chars.append((ch, "UPPER"))
    for ch in string.ascii_lowercase:
        chars.append((ch, "LOWER"))
    for ch in string.digits:
        chars.append((ch, "DIGIT"))
    return chars


def build_default_grid_cells() -> list[dict[str, Any]]:
    """Build deterministic canonical NormBBox definitions for all 186 calibration cells."""
    cells: list[dict[str, Any]] = []
    chars = iter_canonical_characters()
    group_width = (GRID_SAMPLES_PER_CHAR * GRID_CELL_W) + (
        (GRID_SAMPLES_PER_CHAR - 1) * GRID_SAMPLE_GAP_X
    )

    for char_idx, (char_label, char_category) in enumerate(chars):
        row = char_idx // GRID_CHARS_PER_ROW
        col_group = char_idx % GRID_CHARS_PER_ROW
        group_x0 = GRID_ORIGIN_X + col_group * (group_width + GRID_GROUP_GAP_X)
        y0 = GRID_ORIGIN_Y + row * (GRID_CELL_H + GRID_ROW_GAP_Y)

        for sample_idx in range(1, GRID_SAMPLES_PER_CHAR + 1):
            x0 = group_x0 + (sample_idx - 1) * (GRID_CELL_W + GRID_SAMPLE_GAP_X)
            cells.append(
                {
                    "char_label": char_label,
                    "char_category": char_category,
                    "sample_index": sample_idx,
                    "norm_bbox": {
                        "x": round(x0, 6),
                        "y": round(y0, 6),
                        "w": round(GRID_CELL_W, 6),
                        "h": round(GRID_CELL_H, 6),
                    },
                }
            )
    return cells


@dataclass
class GridSliceOutput:
    aligned: bool
    cells: list[GridCellItem]
    crop_paths: dict[str, Path] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)

    def to_payload(self, capture_sheet_id: UUID) -> GridSliceResultPayload:
        return GridSliceResultPayload(
            capture_sheet_id=capture_sheet_id,
            aligned=self.aligned,
            cells=self.cells,
        )


def _compute_cell_metrics(
    cell_bgr: np.ndarray,
    *,
    aligned: bool,
) -> tuple[float, float, float, list[str]]:
    """Compute (ink_ratio, sharpness, quality_score, flags) for a sliced cell BGR crop."""
    ch, cw = cell_bgr.shape[:2]
    if ch < 4 or cw < 4:
        flags = ["EMPTY"]
        if not aligned:
            flags.append("MISALIGNED")
        return 0.0, 0.0, 0.0, flags

    gray = cv2.cvtColor(cell_bgr, cv2.COLOR_BGR2GRAY)

    # Inset inner ROI to avoid counting printed box border pixels as student ink
    pad_x = max(2, int(round(cw * 0.10)))
    pad_y = max(2, int(round(ch * 0.10)))
    inner = gray[pad_y : max(pad_y + 1, ch - pad_y), pad_x : max(pad_x + 1, cw - pad_x)]

    # Adaptive / Otsu binarization against light background
    inner_blur = cv2.GaussianBlur(inner, (3, 3), 0)
    # Use a local contrast-aware threshold so blank white boxes don't trigger Otsu noise
    p90 = float(np.percentile(inner_blur, 90)) if inner_blur.size > 0 else 255.0
    ink_cutoff = min(190.0, max(80.0, p90 - 40.0))
    ink_mask = inner_blur < ink_cutoff
    ink_ratio = float(np.mean(ink_mask)) if ink_mask.size > 0 else 0.0
    ink_ratio = max(0.0, min(1.0, ink_ratio))

    # Laplacian variance sharpness
    lap_var = float(cv2.Laplacian(inner, cv2.CV_64F).var()) if inner.size > 0 else 0.0
    sharpness = max(0.0, lap_var)

    # Border ring check for strokes bleeding across cell boundaries (MERGED)
    border_ring = np.zeros_like(gray, dtype=bool)
    ring_w = max(1, min(3, pad_x // 2))
    ring_h = max(1, min(3, pad_y // 2))
    border_ring[:ring_h, :] = True
    border_ring[-ring_h:, :] = True
    border_ring[:, :ring_w] = True
    border_ring[:, -ring_w:] = True
    border_pixels = gray[border_ring]
    border_ink = float(np.mean(border_pixels < ink_cutoff)) if border_pixels.size > 0 else 0.0

    flags: list[str] = []
    if ink_ratio < EMPTY_INK_THRESHOLD:
        flags.append("EMPTY")
    else:
        if sharpness < BLURRY_SHARPNESS_THRESHOLD:
            flags.append("BLURRY")
        if border_ink > MERGED_BORDER_INK_THRESHOLD:
            flags.append("MERGED")

    if not aligned:
        flags.append("MISALIGNED")

    # Normalized quality score [0.0, 1.0]
    if "EMPTY" in flags:
        quality_score = 0.0
    else:
        if ink_ratio < 0.03:
            ink_score = ink_ratio / 0.03
        elif ink_ratio <= 0.45:
            ink_score = 1.0
        else:
            ink_score = max(0.2, 1.0 - (ink_ratio - 0.45) * 1.5)
        sharp_score = min(1.0, sharpness / 250.0)
        quality_score = 0.45 * ink_score + 0.55 * sharp_score
        if "BLURRY" in flags:
            quality_score *= 0.65
        if "MERGED" in flags:
            quality_score *= 0.60
        if "MISALIGNED" in flags:
            quality_score *= 0.50
        quality_score = max(0.0, min(1.0, quality_score))

    return round(ink_ratio, 6), round(sharpness, 4), round(quality_score, 4), flags


def slice_capture_grid(
    image_or_path: Union[str, Path, Image.Image, np.ndarray],
    *,
    template_layout: dict[str, Any] | None = None,
    output_dir: Union[str, Path, None] = None,
    key_prefix: str = "",
) -> GridSliceOutput:
    """Align a 186-box calibration sheet via corner fiducials and slice all 186 cells."""
    bgr = _load_bgr_image(image_or_path)
    orig_h, orig_w = bgr.shape[:2]

    layout = template_layout or {}
    cell_defs = layout.get("cells") or build_default_grid_cells()

    raw_fiducials = layout.get("fiducials")
    if isinstance(raw_fiducials, dict) and all(k in raw_fiducials for k in ("tl", "tr", "br", "bl")):
        canonical_fid_norm = np.array(
            [raw_fiducials[k] for k in ("tl", "tr", "br", "bl")],
            dtype=np.float32,
        )
    elif isinstance(raw_fiducials, (list, tuple)) and len(raw_fiducials) == 4:
        canonical_fid_norm = np.array(raw_fiducials, dtype=np.float32)
    else:
        canonical_fid_norm = np.array(DEFAULT_CANONICAL_FIDUCIALS, dtype=np.float32)

    pts_px, warnings = detect_corner_fiducials(bgr)
    aligned = pts_px is not None

    if aligned and pts_px is not None:
        canon_px = np.column_stack(
            [
                canonical_fid_norm[:, 0] * float(CANONICAL_GRID_WIDTH),
                canonical_fid_norm[:, 1] * float(CANONICAL_GRID_HEIGHT),
            ]
        ).astype(np.float32)
        h_photo_to_canon, _ = cv2.findHomography(pts_px, canon_px, method=0)
        if h_photo_to_canon is None:
            h_photo_to_canon = cv2.getPerspectiveTransform(pts_px, canon_px)
        warped_canon = cv2.warpPerspective(
            bgr,
            h_photo_to_canon,
            (CANONICAL_GRID_WIDTH, CANONICAL_GRID_HEIGHT),
            flags=cv2.INTER_CUBIC,
            borderValue=(255, 255, 255),
        )
        photo_norm = np.column_stack(
            [pts_px[:, 0] / float(orig_w), pts_px[:, 1] / float(orig_h)]
        ).astype(np.float32)
        h_norm_to_canon, _ = cv2.findHomography(photo_norm, canonical_fid_norm, method=0)
        if h_norm_to_canon is None:
            h_norm_to_canon = cv2.getPerspectiveTransform(photo_norm, canonical_fid_norm)
        try:
            inv_norm_mat = np.linalg.inv(h_norm_to_canon)
        except np.linalg.LinAlgError:
            inv_norm_mat = cv2.getPerspectiveTransform(canonical_fid_norm, photo_norm)
    else:
        warped_canon = cv2.resize(
            bgr,
            (CANONICAL_GRID_WIDTH, CANONICAL_GRID_HEIGHT),
            interpolation=cv2.INTER_AREA,
        )
        inv_norm_mat = None

    out_path = Path(output_dir) if output_dir is not None else None
    if out_path is not None:
        out_path.mkdir(parents=True, exist_ok=True)

    cells: list[GridCellItem] = []
    crop_paths: dict[str, Path] = {}

    for cell_def in cell_defs:
        char_label = str(cell_def["char_label"])
        char_category = str(cell_def["char_category"])
        sample_index = int(cell_def["sample_index"])
        nb = cell_def["norm_bbox"]
        cx = float(nb["x"])
        cy = float(nb["y"])
        cw = float(nb["w"])
        ch = float(nb["h"])

        px1 = max(0, int(round(cx * CANONICAL_GRID_WIDTH)))
        py1 = max(0, int(round(cy * CANONICAL_GRID_HEIGHT)))
        px2 = min(CANONICAL_GRID_WIDTH, max(px1 + 1, int(round((cx + cw) * CANONICAL_GRID_WIDTH))))
        py2 = min(CANONICAL_GRID_HEIGHT, max(py1 + 1, int(round((cy + ch) * CANONICAL_GRID_HEIGHT))))
        crop = warped_canon[py1:py2, px1:px2]

        ink_ratio, sharpness, quality_score, flags = _compute_cell_metrics(crop, aligned=aligned)

        if inv_norm_mat is not None:
            corners_tpl = np.array(
                [[[cx, cy], [cx + cw, cy], [cx + cw, cy + ch], [cx, cy + ch]]],
                dtype=np.float32,
            )
            corners_photo = cv2.perspectiveTransform(corners_tpl, inv_norm_mat)[0]
            mapped_bbox = _clamp_norm_bbox(
                float(np.min(corners_photo[:, 0])),
                float(np.min(corners_photo[:, 1])),
                float(np.max(corners_photo[:, 0])),
                float(np.max(corners_photo[:, 1])),
            )
        else:
            mapped_bbox = NormBBox(x=cx, y=cy, w=cw, h=ch)

        safe_key = f"{char_category}_{char_label}_{sample_index}"
        object_key: str | None = None
        if out_path is not None:
            filename = f"{safe_key}.png"
            dest = out_path / filename
            cv2.imwrite(str(dest), crop)
            crop_paths[safe_key] = dest
            object_key = f"{key_prefix.rstrip('/')}/{filename}" if key_prefix else filename

        cells.append(
            GridCellItem(
                char_label=char_label,
                char_category=char_category,
                sample_index=sample_index,
                norm_bbox=mapped_bbox,
                quality_score=quality_score,
                ink_ratio=ink_ratio,
                sharpness=sharpness,
                flags=flags,
                object_key=object_key,
            )
        )

    return GridSliceOutput(
        aligned=aligned,
        cells=cells,
        crop_paths=crop_paths,
        warnings=warnings,
    )


def generate_synthetic_186_grid_sheet(
    width: int = CANONICAL_GRID_WIDTH,
    height: int = CANONICAL_GRID_HEIGHT,
    *,
    filled_keys: set[str] | None = None,
    blurry_keys: set[str] | None = None,
    merged_keys: set[str] | None = None,
    fill_all_default: bool = True,
    perspective_shift: tuple[float, float] = (0.0, 0.0),
) -> np.ndarray:
    """Generate a synthetic 186-box corner-marked calibration sheet for deterministic tests."""
    img = np.full((height, width, 3), 255, dtype=np.uint8)
    half = max(12, int(round(min(width, height) * 0.015)))

    for fx, fy in DEFAULT_CANONICAL_FIDUCIALS:
        cx = int(round(fx * width))
        cy = int(round(fy * height))
        cv2.rectangle(
            img,
            (max(0, cx - half), max(0, cy - half)),
            (min(width - 1, cx + half), min(height - 1, cy + half)),
            (10, 10, 10),
            thickness=-1,
        )

    cells = build_default_grid_cells()
    for cell in cells:
        nb = cell["norm_bbox"]
        x1 = int(round(nb["x"] * width))
        y1 = int(round(nb["y"] * height))
        x2 = int(round((nb["x"] + nb["w"]) * width))
        y2 = int(round((nb["y"] + nb["h"]) * height))

        # Draw light box border (not dark enough to trigger ink threshold inside inset)
        cv2.rectangle(img, (x1, y1), (x2, y2), (205, 205, 205), thickness=1)

        key = f"{cell['char_category']}_{cell['char_label']}_{cell['sample_index']}"
        should_fill = (key in filled_keys) if filled_keys is not None else fill_all_default
        if should_fill:
            cx = (x1 + x2) // 2
            cy = (y1 + y2) // 2
            cv2.putText(
                img,
                cell["char_label"],
                (max(x1 + 6, cx - 10), min(y2 - 6, cy + 8)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.75,
                (15, 15, 15),
                2,
                cv2.LINE_AA,
            )

        if merged_keys and key in merged_keys:
            # Draw heavy strokes crossing box edges to trigger MERGED flag
            cv2.rectangle(img, (x1, y1), (x2, y2), (10, 10, 10), thickness=4)
            cv2.line(img, (x1, y1 + 4), (x2, y2 - 4), (10, 10, 10), thickness=3)

        if blurry_keys and key in blurry_keys:
            roi = img[y1:y2, x1:x2]
            if roi.size > 0:
                img[y1:y2, x1:x2] = cv2.GaussianBlur(roi, (19, 19), 6.0)

    dx, dy = perspective_shift
    if abs(dx) > 1e-4 or abs(dy) > 1e-4:
        src = np.array(
            [[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]],
            dtype=np.float32,
        )
        dst = np.array(
            [
                [dx * width, dy * height],
                [(1.0 - dx * 0.5) * (width - 1), dy * 1.2 * height],
                [(1.0 - dx) * (width - 1), (1.0 - dy * 0.5) * (height - 1)],
                [dx * 0.5 * width, (1.0 - dy) * (height - 1)],
            ],
            dtype=np.float32,
        )
        mat = cv2.getPerspectiveTransform(src, dst)
        img = cv2.warpPerspective(img, mat, (width, height), borderValue=(255, 255, 255))

    return img


__all__ = [
    "BLURRY_SHARPNESS_THRESHOLD",
    "CANONICAL_GRID_HEIGHT",
    "CANONICAL_GRID_WIDTH",
    "EMPTY_INK_THRESHOLD",
    "GRID_SAMPLES_PER_CHAR",
    "GridSliceOutput",
    "MERGED_BORDER_INK_THRESHOLD",
    "build_default_grid_cells",
    "generate_synthetic_186_grid_sheet",
    "iter_canonical_characters",
    "slice_capture_grid",
]
