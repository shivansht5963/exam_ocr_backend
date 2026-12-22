"""Subprocess PDF verification/extraction, OpenCV corner-fiducial alignment, and multi-page span mapping."""

from __future__ import annotations

import hashlib
import json
import re
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence, Union
from uuid import UUID

import cv2
import numpy as np
from PIL import Image

from shared.schemas import (
    CaptureMode,
    MappingStatus,
    NormBBox,
    PageAlignmentItem,
    PdfPageTextItem,
    SpanSource,
    SuggestedAnswerItem,
    SuggestedSpanItem,
    compute_paper_identity_code,
    decode_page_identity_bits,
    encode_page_identity_bits,
)

DEFAULT_MAX_PDF_BYTES = 25 * 1024 * 1024
DEFAULT_MAX_PDF_PAGES = 30
DEFAULT_PDF_TIMEOUT_SECONDS = 30
DEFAULT_LOW_TEXT_CHAR_THRESHOLD = 20

# Default canonical normalized fiducial centers (TL, TR, BR, BL)
DEFAULT_CANONICAL_FIDUCIALS: tuple[tuple[float, float], ...] = (
    (0.05, 0.05),
    (0.95, 0.05),
    (0.95, 0.95),
    (0.05, 0.95),
)


class PdfVerificationError(ValueError):
    """Raised when a PDF fails isolated verification (oversized, corrupt, >30 pages, timeout)."""

    def __init__(self, error_code: str, message: str) -> None:
        super().__init__(message)
        self.error_code = error_code
        self.message = message


@dataclass
class PdfVerificationResult:
    size_bytes: int
    sha256: str
    page_count: int
    pages: list[PdfPageTextItem]
    extracted_questions: list[dict[str, Any]] = field(default_factory=list)


_SUBPROCESS_PYPDF_SCRIPT = r"""
import json
import sys
from pypdf import PdfReader

pdf_path = sys.argv[1]
max_pages = int(sys.argv[2])
low_text_threshold = int(sys.argv[3])

try:
    reader = PdfReader(pdf_path, strict=False)
except Exception as exc:
    print(json.dumps({"ok": False, "error_code": "CORRUPT_PDF", "message": f"Failed to open PDF: {exc}"}))
    sys.exit(2)

if getattr(reader, "is_encrypted", False):
    try:
        dec = reader.decrypt("")
        if dec == 0:
            print(json.dumps({"ok": False, "error_code": "ENCRYPTED_PDF", "message": "Encrypted PDF is not supported."}))
            sys.exit(2)
    except Exception as exc:
        print(json.dumps({"ok": False, "error_code": "CORRUPT_PDF", "message": f"Failed to decrypt PDF: {exc}"}))
        sys.exit(2)

try:
    page_count = len(reader.pages)
except Exception as exc:
    print(json.dumps({"ok": False, "error_code": "CORRUPT_PDF", "message": f"Corrupt PDF page tree: {exc}"}))
    sys.exit(2)

if page_count <= 0:
    print(json.dumps({"ok": False, "error_code": "CORRUPT_PDF", "message": "PDF contains zero pages."}))
    sys.exit(2)

if page_count > max_pages:
    print(json.dumps({"ok": False, "error_code": "PDF_PAGE_LIMIT_EXCEEDED", "message": f"PDF has {page_count} pages (max {max_pages})."}))
    sys.exit(2)

pages = []
for idx, page in enumerate(reader.pages, start=1):
    try:
        txt = page.extract_text() or ""
    except Exception:
        txt = ""
    stripped = txt.strip()
    char_count = len(stripped)
    pages.append({
        "page_num": idx,
        "text": stripped,
        "char_count": char_count,
        "needs_ocr_fallback": char_count < low_text_threshold,
    })

print(json.dumps({"ok": True, "page_count": page_count, "pages": pages}))
"""


def _extract_questions_from_pages(pages: list[PdfPageTextItem]) -> list[dict[str, Any]]:
    """Heuristic extraction of labelled questions from extracted digital PDF text."""
    q_re = re.compile(
        r"^(?:Q(?:uestion)?\s*\.?\s*(\d+(?:\([a-zA-Z0-9]+\)|[a-zA-Z])?)|(\d+(?:\([a-zA-Z0-9]+\)))[.):]?)\s*(.*)$",
        re.IGNORECASE,
    )
    questions: list[dict[str, Any]] = []
    current: dict[str, Any] | None = None

    for page in pages:
        for line in page.text.splitlines():
            stripped = line.strip()
            if not stripped:
                continue
            m = q_re.match(stripped)
            if m:
                if current is not None:
                    questions.append(current)
                raw_num = m.group(1) or m.group(2)
                label = f"Q{raw_num}" if not str(raw_num).upper().startswith("Q") else str(raw_num)
                rest = (m.group(3) or "").strip()
                current = {
                    "label": label,
                    "page_num": page.page_num,
                    "prompt_text": rest,
                }
            elif current is not None:
                current["prompt_text"] = (
                    f"{current['prompt_text']} {stripped}".strip()
                    if current["prompt_text"]
                    else stripped
                )
    if current is not None:
        questions.append(current)
    return questions


def verify_and_extract_pdf_subprocess(
    pdf_path: Union[str, Path],
    *,
    max_bytes: int = DEFAULT_MAX_PDF_BYTES,
    max_pages: int = DEFAULT_MAX_PDF_PAGES,
    timeout_seconds: int = DEFAULT_PDF_TIMEOUT_SECONDS,
    low_text_char_threshold: int = DEFAULT_LOW_TEXT_CHAR_THRESHOLD,
) -> PdfVerificationResult:
    """Verify PDF bounds & integrity via pypdf in an isolated subprocess and extract text."""
    path = Path(pdf_path)
    if not path.is_file():
        raise PdfVerificationError("FILE_NOT_FOUND", f"PDF file not found: {path}")

    size_bytes = path.stat().st_size
    if size_bytes <= 0:
        raise PdfVerificationError("EMPTY_FILE", "PDF file is empty.")
    if size_bytes > max_bytes:
        raise PdfVerificationError(
            "FILE_TOO_LARGE",
            f"PDF size {size_bytes} bytes exceeds max {max_bytes} bytes.",
        )

    sha256_hash = hashlib.sha256()
    with path.open("rb") as fh:
        head = fh.read(1024)
        if b"%PDF-" not in head:
            raise PdfVerificationError("INVALID_PDF_HEADER", "Missing %PDF- magic header.")
        sha256_hash.update(head)
        while chunk := fh.read(65536):
            sha256_hash.update(chunk)
    digest = sha256_hash.hexdigest()

    try:
        proc = subprocess.run(
            [
                sys.executable,
                "-c",
                _SUBPROCESS_PYPDF_SCRIPT,
                str(path),
                str(max_pages),
                str(low_text_char_threshold),
            ],
            capture_output=True,
            text=True,
            timeout=timeout_seconds,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        raise PdfVerificationError(
            "PDF_TIMEOUT",
            f"PDF verification timed out after {timeout_seconds}s.",
        ) from exc

    stdout = (proc.stdout or "").strip()
    if not stdout:
        stderr = (proc.stderr or "").strip()
        raise PdfVerificationError(
            "CORRUPT_PDF",
            f"PDF subprocess returned empty output (rc={proc.returncode}): {stderr}",
        )

    try:
        data = json.loads(stdout.splitlines()[-1])
    except json.JSONDecodeError as exc:
        raise PdfVerificationError("CORRUPT_PDF", f"Invalid PDF probe JSON: {stdout}") from exc

    if not data.get("ok"):
        raise PdfVerificationError(
            str(data.get("error_code", "CORRUPT_PDF")),
            str(data.get("message", "PDF verification failed.")),
        )

    pages = [PdfPageTextItem.model_validate(item) for item in data["pages"]]
    extracted_questions = _extract_questions_from_pages(pages)
    return PdfVerificationResult(
        size_bytes=size_bytes,
        sha256=digest,
        page_count=int(data["page_count"]),
        pages=pages,
        extracted_questions=extracted_questions,
    )


# ---------------------------------------------------------------------------
# OpenCV 4-Corner Fiducial Detection & Printed Template Alignment
# ---------------------------------------------------------------------------


def _load_bgr_image(image_or_path: Union[str, Path, Image.Image, np.ndarray]) -> np.ndarray:
    if isinstance(image_or_path, (str, Path)):
        bgr = cv2.imread(str(image_or_path), cv2.IMREAD_COLOR)
        if bgr is None:
            raise FileNotFoundError(f"Could not read image: {image_or_path}")
        return bgr
    if isinstance(image_or_path, Image.Image):
        rgb = np.array(image_or_path.convert("RGB"))
        return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    if isinstance(image_or_path, np.ndarray):
        if image_or_path.ndim == 2:
            return cv2.cvtColor(image_or_path, cv2.COLOR_GRAY2BGR)
        return image_or_path.copy()
    raise TypeError(f"Unsupported image input type: {type(image_or_path)}")


def detect_corner_fiducials(
    image_or_path: Union[str, Path, Image.Image, np.ndarray],
) -> tuple[np.ndarray | None, list[str]]:
    """Detect 4 corner square registration fiducials (TL, TR, BR, BL) in pixel coords.

    Returns ``(points_4x2_float32, warnings)`` or ``(None, warnings)`` if fewer than 4
    valid corner fiducials were detected.
    """
    bgr = _load_bgr_image(image_or_path)
    h, w = bgr.shape[:2]
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (3, 3), 0)
    _, thresh = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)

    contours, _ = cv2.findContours(thresh, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    img_area = float(h * w)
    min_area = max(36.0, img_area * 0.00010)
    max_area = img_area * 0.03

    corners = (
        (0.0, 0.0),
        (float(w), 0.0),
        (float(w), float(h)),
        (0.0, float(h)),
    )
    best_per_quad: list[tuple[float, tuple[float, float]] | None] = [None, None, None, None]

    for contour in contours:
        area = cv2.contourArea(contour)
        if area < min_area or area > max_area:
            continue

        x, y, bw, bh = cv2.boundingRect(contour)
        if bw <= 0 or bh <= 0:
            continue
        aspect = bw / float(bh)
        if aspect < 0.65 or aspect > 1.55:
            continue

        rect_area = float(bw * bh)
        fill_ratio = area / rect_area
        if fill_ratio < 0.68:
            continue

        peri = cv2.arcLength(contour, True)
        approx = cv2.approxPolyDP(contour, 0.04 * peri, True)
        if len(approx) < 4 or len(approx) > 8:
            continue

        moments = cv2.moments(contour)
        if moments["m00"] <= 1e-6:
            continue
        cx = float(moments["m10"] / moments["m00"])
        cy = float(moments["m01"] / moments["m00"])

        # Determine quadrant (allow central margin exclusion for robustness)
        if cx < w * 0.45 and cy < h * 0.45:
            q_idx = 0
        elif cx > w * 0.55 and cy < h * 0.45:
            q_idx = 1
        elif cx > w * 0.55 and cy > h * 0.55:
            q_idx = 2
        elif cx < w * 0.45 and cy > h * 0.55:
            q_idx = 3
        else:
            continue

        corner_x, corner_y = corners[q_idx]
        dist_norm = ((cx - corner_x) ** 2 + (cy - corner_y) ** 2) ** 0.5 / max(w, h)
        # Higher score for square, high-fill markers close to the corner
        score = fill_ratio - abs(1.0 - aspect) * 0.5 - dist_norm * 1.5
        prev = best_per_quad[q_idx]
        if prev is None or score > prev[0]:
            best_per_quad[q_idx] = (score, (cx, cy))

    missing = [i for i, item in enumerate(best_per_quad) if item is None]
    if missing:
        return None, [f"missing_corner_fiducials:{missing}"]

    pts = np.array([item[1] for item in best_per_quad if item is not None], dtype=np.float32)
    return pts, []


def generate_synthetic_fiducial_sheet(
    width: int = 1000,
    height: int = 1400,
    *,
    fiducials_norm: Sequence[tuple[float, float]] = DEFAULT_CANONICAL_FIDUCIALS,
    marker_size_px: int = 34,
    boxes: Sequence[dict[str, Any]] | None = None,
    perspective_shift: tuple[float, float] = (0.0, 0.0),
    paper_version: str | None = None,
    page_number: int | None = None,
) -> np.ndarray:
    """Create a synthetic white sheet with 4 black square corner fiducials (and optional boxes/marker)."""
    img = np.full((height, width, 3), 255, dtype=np.uint8)
    half = marker_size_px // 2

    for fx, fy in fiducials_norm:
        cx = int(round(fx * width))
        cy = int(round(fy * height))
        x1 = max(0, cx - half)
        y1 = max(0, cy - half)
        x2 = min(width - 1, cx + half)
        y2 = min(height - 1, cy + half)
        cv2.rectangle(img, (x1, y1), (x2, y2), (10, 10, 10), thickness=-1)

    if paper_version is not None and page_number is not None:
        cv2.rectangle(
            img,
            (int(round(0.452 * width)), int(round(0.012 * height))),
            (int(round(0.548 * width)), int(round(0.054 * height))),
            (255, 255, 255),
            thickness=-1,
        )
        cv2.rectangle(
            img,
            (int(round(0.458 * width)), int(round(0.017 * height))),
            (int(round(0.542 * width)), int(round(0.0205 * height))),
            (10, 10, 10),
            thickness=-1,
        )
        cv2.rectangle(
            img,
            (int(round(0.458 * width)), int(round(0.0465 * height))),
            (int(round(0.542 * width)), int(round(0.050 * height))),
            (10, 10, 10),
            thickness=-1,
        )
        bits = encode_page_identity_bits(paper_version, int(page_number))
        for row in range(2):
            y1_n = 0.024 + row * 0.010
            y2_n = y1_n + 0.010
            for col in range(8):
                if bits[row * 8 + col]:
                    x1_n = 0.458 + col * 0.0105
                    x2_n = x1_n + 0.0105
                    cv2.rectangle(
                        img,
                        (int(round(x1_n * width)), int(round(y1_n * height))),
                        (int(round(x2_n * width)), int(round(y2_n * height))),
                        (10, 10, 10),
                        thickness=-1,
                    )

    if boxes:
        for box in boxes:
            nb = box.get("norm_bbox", box)
            bx1 = int(round(float(nb["x"]) * width))
            by1 = int(round(float(nb["y"]) * height))
            bx2 = int(round((float(nb["x"]) + float(nb["w"])) * width))
            by2 = int(round((float(nb["y"]) + float(nb["h"])) * height))
            cv2.rectangle(img, (bx1, by1), (bx2, by2), (180, 180, 180), thickness=2)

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


def _clamp_norm_bbox(x1: float, y1: float, x2: float, y2: float) -> NormBBox:
    cx1 = max(0.0, min(0.999, x1))
    cy1 = max(0.0, min(0.999, y1))
    cx2 = max(cx1 + 0.001, min(1.0, x2))
    cy2 = max(cy1 + 0.001, min(1.0, y2))
    return NormBBox(
        x=round(cx1, 6),
        y=round(cy1, 6),
        w=round(min(1.0 - cx1, cx2 - cx1), 6),
        h=round(min(1.0 - cy1, cy2 - cy1), 6),
    )


def _extract_canonical_fiducials(template_layout: dict[str, Any]) -> np.ndarray:
    raw = template_layout.get("fiducials")
    if isinstance(raw, dict):
        keys = ("tl", "tr", "br", "bl")
        if all(k in raw for k in keys):
            return np.array([raw[k] for k in keys], dtype=np.float32)
    elif isinstance(raw, (list, tuple)) and len(raw) == 4:
        return np.array(raw, dtype=np.float32)
    return np.array(DEFAULT_CANONICAL_FIDUCIALS, dtype=np.float32)


def _is_continuation_template_page(template_layout: dict[str, Any], page_number: int) -> bool:
    for p_entry in template_layout.get("pages") or []:
        if p_entry.get("page_number") is not None and int(p_entry["page_number"]) == int(page_number):
            if bool(p_entry.get("is_continuation_page")):
                return True
    for cb in template_layout.get("continuation_boxes") or []:
        if cb.get("page_number") is not None and int(cb["page_number"]) == int(page_number):
            return True
    return False


def _extract_continuation_boxes(
    template_layout: dict[str, Any], page_number: int | None = None
) -> list[dict[str, Any]]:
    raw = template_layout.get("continuation_boxes") or []
    result: list[dict[str, Any]] = []
    for entry in raw:
        if page_number is not None and entry.get("page_number") is not None:
            if int(entry["page_number"]) != int(page_number):
                continue
        nb = entry.get("norm_bbox") or entry.get("bbox")
        if not nb:
            continue
        result.append(
            {
                "label": str(entry.get("label") or "CONTINUATION"),
                "page_number": int(entry.get("page_number") or (page_number or 1)),
                "norm_bbox": {
                    "x": float(nb["x"]),
                    "y": float(nb["y"]),
                    "w": float(nb["w"]),
                    "h": float(nb["h"]),
                },
            }
        )
    return result


def _extract_template_boxes(template_layout: dict[str, Any], page_number: int | None = None) -> list[dict[str, Any]]:
    if page_number is not None and _is_continuation_template_page(template_layout, int(page_number)):
        return []
    boxes = template_layout.get("boxes") or template_layout.get("questions") or []
    is_multi_page = bool(template_layout.get("multi_page")) or int(template_layout.get("page_count") or 1) > 1
    result: list[dict[str, Any]] = []
    for idx, entry in enumerate(boxes):
        entry_page = entry.get("page_number")
        if page_number is not None:
            if entry_page is not None:
                if int(entry_page) != int(page_number):
                    continue
            elif is_multi_page or int(page_number) != 1:
                continue
        nb = entry.get("norm_bbox") or entry.get("bbox") or entry
        label = str(entry.get("question_label") or entry.get("label") or f"Q{idx + 1}")
        result.append(
            {
                "question_label": label,
                "norm_bbox": {
                    "x": float(nb["x"]),
                    "y": float(nb["y"]),
                    "w": float(nb["w"]),
                    "h": float(nb["h"]),
                },
                "span_order": int(entry.get("span_order", 1)),
            }
        )
    return result


def _sample_canonical_rect_mean(
    gray: np.ndarray,
    inv_mat: np.ndarray,
    x1_n: float,
    y1_n: float,
    x2_n: float,
    y2_n: float,
) -> float:
    h, w = gray.shape[:2]
    xs = np.linspace(x1_n, x2_n, 3, dtype=np.float32)
    ys = np.linspace(y1_n, y2_n, 3, dtype=np.float32)
    pts = np.array([[[float(x), float(y)] for y in ys for x in xs]], dtype=np.float32)
    mapped = cv2.perspectiveTransform(pts, inv_mat)[0]
    vals: list[float] = []
    for mx, my in mapped:
        px = min(w - 1, max(0, int(round(float(mx) * w))))
        py = min(h - 1, max(0, int(round(float(my) * h))))
        vals.append(float(gray[py, px]))
    return float(np.mean(vals)) if vals else 255.0


def _decode_page_identity_strip(gray: np.ndarray, inv_mat: np.ndarray) -> tuple[bool, tuple[int, int] | None]:
    """Decode centered 16-bit paper/page marker if present on printed template page."""
    white_top = _sample_canonical_rect_mean(gray, inv_mat, 0.464, 0.013, 0.536, 0.0152)
    top_sync = _sample_canonical_rect_mean(gray, inv_mat, 0.464, 0.0178, 0.536, 0.0196)
    bottom_sync = _sample_canonical_rect_mean(gray, inv_mat, 0.464, 0.0474, 0.536, 0.0492)
    if white_top < 165.0 or (white_top - max(top_sync, bottom_sync)) < 45.0:
        return False, None

    thresh = 0.5 * (white_top + 0.5 * (top_sync + bottom_sync))
    bits: list[int] = []
    cell_w = 0.0105
    cell_h = 0.010
    mx = cell_w * 0.28
    my = cell_h * 0.28
    for row in range(2):
        y1_c = 0.024 + row * cell_h + my
        y2_c = 0.024 + (row + 1) * cell_h - my
        for col in range(8):
            x1_c = 0.458 + col * cell_w + mx
            x2_c = 0.458 + (col + 1) * cell_w - mx
            val = _sample_canonical_rect_mean(gray, inv_mat, x1_c, y1_c, x2_c, y2_c)
            bits.append(1 if val < thresh else 0)
    return True, decode_page_identity_bits(bits)


_TAG_IDENTITY_RE = re.compile(r"TAG:([A-Za-z0-9._\-]+)\|P(\d+)", re.IGNORECASE)
_TEXT_PV_RE = re.compile(r"Paper\s+Version:\s*([A-Za-z0-9._\-]+)", re.IGNORECASE)
_TEXT_PN_RE = re.compile(r"\bPage\s+(\d+)\b", re.IGNORECASE)


def _parse_header_identity_text(text: str | None) -> tuple[str | None, int | None]:
    raw = str(text or "").strip()
    if not raw:
        return None, None
    m = _TAG_IDENTITY_RE.search(raw)
    if m:
        return m.group(1), int(m.group(2))
    pv_m = _TEXT_PV_RE.search(raw)
    pn_m = _TEXT_PN_RE.search(raw)
    return (pv_m.group(1) if pv_m else None), (int(pn_m.group(1)) if pn_m else None)


def _transform_norm_bbox(nb: dict[str, Any], inv_mat: np.ndarray) -> NormBBox:
    corners_tpl = np.array(
        [
            [
                [nb["x"], nb["y"]],
                [nb["x"] + nb["w"], nb["y"]],
                [nb["x"] + nb["w"], nb["y"] + nb["h"]],
                [nb["x"], nb["y"] + nb["h"]],
            ]
        ],
        dtype=np.float32,
    )
    corners_photo = cv2.perspectiveTransform(corners_tpl, inv_mat)[0]
    xs = corners_photo[:, 0]
    ys = corners_photo[:, 1]
    return _clamp_norm_bbox(
        float(np.min(xs)),
        float(np.min(ys)),
        float(np.max(xs)),
        float(np.max(ys)),
    )


@dataclass
class TemplateAlignmentResult:
    aligned: bool
    homography: list[list[float]] | None
    inverse_homography: list[list[float]] | None
    detected_fiducials_norm: list[list[float]] | None
    quality_warnings: list[str]
    mapped_boxes: list[dict[str, Any]]
    is_continuation_page: bool = False
    continuation_boxes: list[dict[str, Any]] = field(default_factory=list)


def align_printed_template(
    image_or_path: Union[str, Path, Image.Image, np.ndarray],
    template_layout: dict[str, Any],
    *,
    page_number: int | None = None,
    expected_paper_version: str | None = None,
    page_header_text: str | None = None,
) -> TemplateAlignmentResult:
    """Detect 4 corner fiducials, verify paper/page identity, compute homography, and map page boxes."""
    bgr = _load_bgr_image(image_or_path)
    h, w = bgr.shape[:2]

    page_count_raw = template_layout.get("page_count")
    if page_number is not None and page_count_raw is not None:
        max_pages_in_tpl = int(page_count_raw)
        if int(page_number) < 1 or int(page_number) > max_pages_in_tpl:
            return TemplateAlignmentResult(
                aligned=False,
                homography=None,
                inverse_homography=None,
                detected_fiducials_norm=None,
                quality_warnings=[
                    f"page_number_out_of_template_range:got_{int(page_number)}_max_{max_pages_in_tpl}"
                ],
                mapped_boxes=[],
                is_continuation_page=False,
                continuation_boxes=[],
            )

    is_cont_page = page_number is not None and _is_continuation_template_page(
        template_layout, int(page_number)
    )
    raw_cont_boxes = _extract_continuation_boxes(template_layout, page_number=page_number)
    template_boxes = _extract_template_boxes(template_layout, page_number=page_number)

    pts_px, warnings = detect_corner_fiducials(bgr)
    if pts_px is None:
        fallback_boxes = [
            {
                "question_label": box["question_label"],
                "span_order": box["span_order"],
                "norm_bbox": NormBBox.model_validate(box["norm_bbox"]),
                "source": SpanSource.TEMPLATE_BOX,
                "is_confirmed": False,
            }
            for box in template_boxes
        ]
        fallback_cont = [
            {
                "label": cb["label"],
                "page_number": cb["page_number"],
                "norm_bbox": NormBBox.model_validate(cb["norm_bbox"]).model_dump(mode="json"),
                "is_confirmed": False,
            }
            for cb in raw_cont_boxes
        ]
        return TemplateAlignmentResult(
            aligned=False,
            homography=None,
            inverse_homography=None,
            detected_fiducials_norm=None,
            quality_warnings=warnings,
            mapped_boxes=fallback_boxes,
            is_continuation_page=is_cont_page,
            continuation_boxes=fallback_cont,
        )

    photo_norm = np.column_stack([pts_px[:, 0] / float(w), pts_px[:, 1] / float(h)]).astype(np.float32)
    canonical_norm = _extract_canonical_fiducials(template_layout)

    homography_mat, _ = cv2.findHomography(photo_norm, canonical_norm, method=0)
    if homography_mat is None:
        homography_mat = cv2.getPerspectiveTransform(photo_norm, canonical_norm)

    try:
        inv_mat = np.linalg.inv(homography_mat)
    except np.linalg.LinAlgError:
        inv_mat = cv2.getPerspectiveTransform(canonical_norm, photo_norm)

    identity_warnings: list[str] = []
    exp_pv = expected_paper_version or template_layout.get("paper_version")
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    strip_present, decoded_strip = _decode_page_identity_strip(gray, inv_mat)
    if strip_present:
        if decoded_strip is None:
            identity_warnings.append("unreadable_page_identity_strip")
        else:
            dec_paper_code, dec_page_num = decoded_strip
            if exp_pv and dec_paper_code != compute_paper_identity_code(str(exp_pv)):
                identity_warnings.append("paper_version_mismatch")
            if page_number is not None and dec_page_num != int(page_number):
                identity_warnings.append(
                    f"page_number_mismatch:expected_{int(page_number)}_got_{dec_page_num}"
                )

    hdr_pv, hdr_pn = _parse_header_identity_text(page_header_text)
    if hdr_pv and exp_pv and hdr_pv.strip().upper() != str(exp_pv).strip().upper():
        if "paper_version_mismatch" not in identity_warnings:
            identity_warnings.append("paper_version_mismatch")
    if hdr_pn is not None and page_number is not None and hdr_pn != int(page_number):
        msg = f"page_number_mismatch:expected_{int(page_number)}_got_{hdr_pn}"
        if not any(w.startswith("page_number_mismatch") for w in identity_warnings):
            identity_warnings.append(msg)

    identity_ok = len(identity_warnings) == 0

    mapped_boxes: list[dict[str, Any]] = []
    for box in template_boxes:
        mapped_norm = _transform_norm_bbox(box["norm_bbox"], inv_mat)
        mapped_boxes.append(
            {
                "question_label": box["question_label"],
                "span_order": box["span_order"],
                "norm_bbox": mapped_norm,
                "source": SpanSource.TEMPLATE_BOX,
                "is_confirmed": bool(identity_ok),
            }
        )

    mapped_cont_boxes: list[dict[str, Any]] = []
    for cb in raw_cont_boxes:
        mapped_cont_boxes.append(
            {
                "label": cb["label"],
                "page_number": cb["page_number"],
                "norm_bbox": _transform_norm_bbox(cb["norm_bbox"], inv_mat).model_dump(mode="json"),
                "is_confirmed": bool(identity_ok),
            }
        )

    return TemplateAlignmentResult(
        aligned=identity_ok,
        homography=[[float(v) for v in row] for row in homography_mat.tolist()],
        inverse_homography=[[float(v) for v in row] for row in inv_mat.tolist()],
        detected_fiducials_norm=[[float(v) for v in row] for row in photo_norm.tolist()],
        quality_warnings=identity_warnings,
        mapped_boxes=mapped_boxes,
        is_continuation_page=is_cont_page,
        continuation_boxes=mapped_cont_boxes,
    )


# ---------------------------------------------------------------------------
# Ordinary Paper Multi-Page Label Parsing & Span Mapping
# ---------------------------------------------------------------------------

_LABEL_LINE_RE = re.compile(
    r"^\s*(?:(?P<prefix>Q(?:uestion)?|Ans(?:wer)?)\s*\.?\s*)?"
    r"(?P<num>\d+(?:\s*\([a-zA-Z0-9]+\)|[a-zA-Z])?)"
    r"(?:\s*[.):\-])?"
    r"(?P<cont>\s*(?:\(?\s*(?:continued|contd?\.?)\s*\)?))?"
    r"(?:\s+|$)(?P<rest>.*)$",
    re.IGNORECASE,
)

_CONT_ONLY_RE = re.compile(
    r"^\s*(?:\(?\s*(?:continued|contd?\.?)\s*(?:from\s+page\s+\d+)?\s*\)?)\s*$",
    re.IGNORECASE,
)


def _canonicalize_label(raw_label: str) -> str:
    cleaned = re.sub(r"\s+", "", str(raw_label or "")).upper()
    cleaned = re.sub(r"^(?:QUESTION|ANSWER|ANS|Q)\.?0*", "", cleaned)
    return cleaned


def _build_expected_lookup(expected_labels: Sequence[str]) -> tuple[list[str], dict[str, str]]:
    ordered = [str(lbl) for lbl in expected_labels]
    lookup: dict[str, str] = {}
    for lbl in ordered:
        lookup[_canonicalize_label(lbl)] = lbl
        lookup[lbl.strip().upper()] = lbl
    return ordered, lookup


def _resolve_label_match(
    candidate_num: str,
    has_explicit_prefix: bool,
    expected_lookup: dict[str, str],
) -> str | None:
    canon = _canonicalize_label(candidate_num)
    if canon in expected_lookup:
        return expected_lookup[canon]
    if f"Q{canon}" in expected_lookup:
        return expected_lookup[f"Q{canon}"]
    # Avoid matching bare numbers like "10" in math equations unless explicit Q/Ans prefix or exact punctuation
    if has_explicit_prefix:
        # e.g., Q3(a) when expected is Q3
        base_num = re.match(r"^(\d+)", canon)
        if base_num and base_num.group(1) in expected_lookup:
            return expected_lookup[base_num.group(1)]
    return None


def _normalize_page_entry(page: Any, default_num: int) -> tuple[UUID | str, int, int]:
    if isinstance(page, dict):
        pid = page.get("page_id") or page.get("id") or f"page-{default_num}"
        pnum = int(page.get("page_number", default_num))
        prev = int(page.get("page_revision", 1))
        return pid, pnum, prev
    pid = getattr(page, "page_id", None) or getattr(page, "id", f"page-{default_num}")
    pnum = int(getattr(page, "page_number", default_num))
    prev = int(getattr(page, "page_revision", 1))
    return pid, pnum, prev


def map_ordinary_paper_pages(
    pages: Sequence[Any],
    ocr_texts_or_regions: Union[dict[Any, Any], Sequence[Any]],
    expected_labels: Sequence[str],
) -> list[SuggestedAnswerItem]:
    """Parse question labels & continuations across multi-page ordinary paper submissions."""
    ordered_labels, expected_lookup = _build_expected_lookup(expected_labels)
    spans_by_label: dict[str, list[SuggestedSpanItem]] = {lbl: [] for lbl in ordered_labels}
    ambiguous_labels: set[str] = set()

    # Build sorted page descriptors
    page_infos = [
        _normalize_page_entry(p, idx + 1) for idx, p in enumerate(pages)
    ]
    page_infos.sort(key=lambda item: item[1])
    page_by_num = {pnum: (pid, pnum, prev) for pid, pnum, prev in page_infos}
    page_by_id = {str(pid): (pid, pnum, prev) for pid, pnum, prev in page_infos}

    # Normalize ocr_texts_or_regions into per-page entries sorted by page_number
    page_inputs: dict[int, list[dict[str, Any]]] = {pnum: [] for _, pnum, _ in page_infos}
    if isinstance(ocr_texts_or_regions, dict):
        for key, val in ocr_texts_or_regions.items():
            if isinstance(key, int) and key in page_by_num:
                pnum = key
            elif str(key) in page_by_id:
                pnum = page_by_id[str(key)][1]
            else:
                try:
                    pnum = int(key)
                except (TypeError, ValueError):
                    continue
            if pnum not in page_inputs:
                continue
            if isinstance(val, str):
                page_inputs[pnum].append({"text": val})
            elif isinstance(val, list):
                for item in val:
                    page_inputs[pnum].append(item if isinstance(item, dict) else {"text": str(item)})
            elif isinstance(val, dict):
                page_inputs[pnum].append(val)
    else:
        for idx, item in enumerate(ocr_texts_or_regions):
            if isinstance(item, str):
                pnum = page_infos[idx][1] if idx < len(page_infos) else idx + 1
                if pnum in page_inputs:
                    page_inputs[pnum].append({"text": item})
            elif isinstance(item, dict):
                if "page_number" in item and int(item["page_number"]) in page_by_num:
                    pnum = int(item["page_number"])
                elif "page_id" in item and str(item["page_id"]) in page_by_id:
                    pnum = page_by_id[str(item["page_id"])][1]
                else:
                    pnum = page_infos[idx][1] if idx < len(page_infos) else idx + 1
                if pnum in page_inputs:
                    page_inputs[pnum].append(item)

    active_label: str | None = None

    for pid, pnum, prev in page_infos:
        entries = page_inputs.get(pnum, [])
        # Case A: explicit bounding-box regions supplied on this page
        if entries and all("norm_bbox" in e for e in entries):
            for region in entries:
                text = str(region.get("text", "")).strip()
                nb = NormBBox.model_validate(region["norm_bbox"])
                matched: str | None = None
                if region.get("question_label"):
                    matched = _resolve_label_match(str(region["question_label"]), True, expected_lookup)
                else:
                    first_line = text.splitlines()[0] if text else ""
                    m = _LABEL_LINE_RE.match(first_line)
                    if m:
                        has_prefix = bool(m.group("prefix")) or "." in first_line[:8] or ")" in first_line[:8]
                        matched = _resolve_label_match(m.group("num"), has_prefix, expected_lookup)
                    elif _CONT_ONLY_RE.match(first_line) and active_label is not None:
                        matched = active_label

                if matched is not None:
                    active_label = matched
                    if region.get("ambiguous"):
                        ambiguous_labels.add(matched)
                    spans_by_label[matched].append(
                        SuggestedSpanItem(
                            page_id=pid if isinstance(pid, UUID) else UUID(str(pid)),
                            page_revision=prev,
                            span_order=len(spans_by_label[matched]) + 1,
                            norm_bbox=nb,
                            source=SpanSource.OCR_SUGGESTED,
                            is_confirmed=False,
                        )
                    )
            continue

        # Case B: full-page text lines -> segment vertically by detected label headers
        all_lines: list[str] = []
        for e in entries:
            all_lines.extend(str(e.get("text", "")).splitlines())
        non_empty = [ln.rstrip() for ln in all_lines if ln.strip()]
        if not non_empty:
            continue

        segments: list[tuple[str, int, int, bool]] = []
        cur_label: str | None = None
        cur_start = 0
        cur_ambiguous = False

        for line_idx, line in enumerate(non_empty):
            if _CONT_ONLY_RE.match(line):
                if cur_label is None and active_label is not None:
                    cur_label = active_label
                    cur_start = line_idx
                continue

            m = _LABEL_LINE_RE.match(line)
            if m:
                has_prefix = bool(m.group("prefix"))
                has_punct = bool(re.match(r"^\s*\d+(?:\([a-zA-Z0-9]+\))?\s*[.):]", line))
                is_cont = bool(m.group("cont"))
                matched = _resolve_label_match(
                    m.group("num"),
                    has_prefix or has_punct or is_cont,
                    expected_lookup,
                )
                if matched is not None:
                    if cur_label is not None:
                        segments.append((cur_label, cur_start, line_idx, cur_ambiguous))
                    cur_label = matched
                    cur_start = line_idx
                    cur_ambiguous = False
                    continue

        if cur_label is not None:
            segments.append((cur_label, cur_start, len(non_empty), cur_ambiguous))
        elif active_label is not None:
            # Entire page is an unlabelled continuation from previous page's trailing answer
            segments.append((active_label, 0, len(non_empty), True))

        total_lines = max(1, len(non_empty))
        for seg_label, start_idx, end_idx, seg_amb in segments:
            y1 = max(0.02, (start_idx / float(total_lines)) * 0.96 + 0.02)
            y2 = min(0.98, (end_idx / float(total_lines)) * 0.96 + 0.02)
            nb = _clamp_norm_bbox(0.04, y1, 0.96, max(y1 + 0.05, y2))
            if seg_amb:
                ambiguous_labels.add(seg_label)
            active_label = seg_label
            spans_by_label[seg_label].append(
                SuggestedSpanItem(
                    page_id=pid if isinstance(pid, UUID) else UUID(str(pid)),
                    page_revision=prev,
                    span_order=len(spans_by_label[seg_label]) + 1,
                    norm_bbox=nb,
                    source=SpanSource.OCR_SUGGESTED,
                    is_confirmed=False,
                )
            )

    suggestions: list[SuggestedAnswerItem] = []
    for lbl in ordered_labels:
        spans = spans_by_label[lbl]
        if not spans:
            status = MappingStatus.POTENTIALLY_BLANK
        elif lbl in ambiguous_labels:
            status = MappingStatus.AMBIGUOUS
        else:
            status = MappingStatus.MAPPED
        suggestions.append(
            SuggestedAnswerItem(
                question_label=lbl,
                mapping_status=status,
                spans=spans,
            )
        )
    return suggestions


__all__ = [
    "DEFAULT_CANONICAL_FIDUCIALS",
    "DEFAULT_LOW_TEXT_CHAR_THRESHOLD",
    "DEFAULT_MAX_PDF_BYTES",
    "DEFAULT_MAX_PDF_PAGES",
    "DEFAULT_PDF_TIMEOUT_SECONDS",
    "PdfVerificationError",
    "PdfVerificationResult",
    "TemplateAlignmentResult",
    "align_printed_template",
    "detect_corner_fiducials",
    "generate_synthetic_fiducial_sheet",
    "map_ordinary_paper_pages",
    "verify_and_extract_pdf_subprocess",
]
