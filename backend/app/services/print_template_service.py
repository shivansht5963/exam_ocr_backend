"""Pure-Python ReportLab PDF renderer for student papers (with 4 corner fiducials) and teacher key summaries."""

from __future__ import annotations

import hashlib
import io
import math
from dataclasses import dataclass
from datetime import datetime, timezone
from decimal import Decimal
from typing import Any
from uuid import UUID, uuid4

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.utils import simpleSplit
from reportlab.pdfgen import canvas
from sqlalchemy.ext.asyncio import AsyncSession

from backend.app.core.errors import AppError
from backend.app.db.models import MediaObject
from backend.app.services.storage_service import StorageBackend
from shared.schemas import (
    CaptureMode,
    MediaLifecycleState,
    MediaPurpose,
    NormBBox,
    compute_paper_identity_code,
    encode_page_identity_bits,
    format_mark,
)

TEMPLATE_VERSION = "v2"
LINE_PITCH = 8 * 72 / 25.4  # 8 mm on an A4 print at actual size
INK = colors.HexColor("#182B33")
MUTED = colors.HexColor("#455B61")


def _wrap(text: str, font: str, size: float, width: float) -> list[str]:
    """Wrap ordinary prose and split long identifiers which simpleSplit leaves unbroken."""
    from reportlab.pdfbase.pdfmetrics import stringWidth
    lines = []
    for line in simpleSplit(text, font, size, width):
        if stringWidth(line, font, size) <= width:
            lines.append(line)
            continue
        chunk, used = "", 0.0
        for char in line:
            advance = stringWidth(char, font, size)
            if used + advance > width:
                lines.append(chunk)
                chunk, used = "", 0.0
            chunk += char
            used += advance
        lines.append(chunk)
    return lines or [""]


def _ruled_area(c: canvas.Canvas, left: float, top: float, width: float, rows: int) -> float:
    """The whole region is an OCR target. Keep printed words and marks outside."""
    height = LINE_PITCH * rows + 7
    c.saveState()
    c.setLineWidth(0.55)
    c.setStrokeColor(colors.HexColor("#95A2A6"))
    c.rect(left, top - height, width, height)
    c.setLineWidth(0.45)
    c.setStrokeColor(colors.HexColor("#BAC4C7"))
    for n in range(1, rows + 1):
        y = top - LINE_PITCH * n
        c.line(left + 7, y, left + width - 7, y)
    c.restoreState()
    return height


# Canonical top-left normalized fiducial centers matching worker/pdf_and_template.py
CANONICAL_FIDUCIALS: dict[str, tuple[float, float]] = {
    "tl": (0.05, 0.05),
    "tr": (0.95, 0.05),
    "br": (0.95, 0.95),
    "bl": (0.05, 0.95),
}

FIDUCIAL_SIZE_PT = 22.0


@dataclass(frozen=True)
class StudentPrintQuestion:
    exam_question_id: UUID
    label: str
    subpart: str | None
    prompt_text: str
    max_marks: Decimal
    is_required: bool
    choice_group_code: str | None


@dataclass(frozen=True)
class StudentPrintChoiceGroup:
    group_code: str
    title: str
    required_count: int
    total_options: int
    selection_policy: str


@dataclass(frozen=True)
class TeacherKeyPrintItem:
    label: str
    subpart: str | None
    prompt_text: str
    max_marks: Decimal
    mark_step: Decimal
    is_required: bool
    choice_group_code: str | None
    reference_text: str
    criteria: list[dict[str, Any]]


def compute_paper_version(exam_id: UUID, paper_revision: int) -> str:
    """Build an opaque non-PII paper version identifier."""
    short_id = str(exam_id).split("-")[0].upper()
    return f"PV-{short_id}-R{paper_revision}"


def _draw_page_identity_marker(
    c: canvas.Canvas,
    page_w: float,
    page_h: float,
    *,
    paper_version: str,
    page_number: int,
) -> None:
    """Draw a compact machine-readable 16-bit paper+page marker in top-center quiet zone."""
    c.saveState()
    # White quiet zone background centered in x=[0.452, 0.548], y=[0.012, 0.054]
    qx = 0.452 * page_w
    qw = (0.548 - 0.452) * page_w
    qy_bottom = (1.0 - 0.054) * page_h
    qh = (0.054 - 0.012) * page_h
    c.setFillColor(colors.white)
    c.rect(qx, qy_bottom, qw, qh, stroke=0, fill=1)

    # Top and bottom sync bars
    bx = 0.458 * page_w
    bw = (0.542 - 0.458) * page_w
    c.setFillColor(colors.black)
    c.rect(bx, (1.0 - 0.0205) * page_h, bw, (0.0205 - 0.017) * page_h, stroke=0, fill=1)
    c.rect(bx, (1.0 - 0.050) * page_h, bw, (0.050 - 0.0465) * page_h, stroke=0, fill=1)

    # 2x8 bit cells
    bits = encode_page_identity_bits(paper_version, page_number)
    cell_w = 0.0105 * page_w
    cell_h = 0.010 * page_h
    for row in range(2):
        y_top_n = 0.024 + row * 0.010
        y_bottom_pt = (1.0 - (y_top_n + 0.010)) * page_h
        for col in range(8):
            bit = bits[row * 8 + col]
            if bit:
                c.setFillColor(colors.black)
                c.rect(
                    (0.458 + col * 0.0105) * page_w,
                    y_bottom_pt,
                    cell_w,
                    cell_h,
                    stroke=0,
                    fill=1,
                )
    c.restoreState()


def _draw_corner_fiducials(c: canvas.Canvas, page_w: float, page_h: float) -> None:
    """Draw 4 black square registration fiducials at canonical normalized coordinates."""
    half = FIDUCIAL_SIZE_PT / 2.0
    c.saveState()
    c.setFillColor(colors.black)
    c.setStrokeColor(colors.black)
    for fx, fy in CANONICAL_FIDUCIALS.values():
        cx = fx * page_w
        cy = (1.0 - fy) * page_h
        c.rect(cx - half, cy - half, FIDUCIAL_SIZE_PT, FIDUCIAL_SIZE_PT, stroke=0, fill=1)
    c.restoreState()


def _draw_student_page_header(
    c: canvas.Canvas,
    *,
    page_w: float,
    page_h: float,
    exam_title: str,
    paper_version: str,
    page_number: int,
    total_marks: Decimal,
    capture_mode: CaptureMode,
    is_continuation_page: bool = False,
) -> float:
    """Draw 4 corner fiducials and opaque non-PII page header; return starting y_pt below header."""
    _draw_corner_fiducials(c, page_w, page_h)
    _draw_page_identity_marker(
        c,
        page_w,
        page_h,
        paper_version=paper_version,
        page_number=page_number,
    )

    left, right = 0.095 * page_w, 0.905 * page_w
    y = page_h - 49
    c.saveState()
    c.setFillColor(MUTED)
    c.setFont("Helvetica-Bold", 8.5)
    c.drawString(left, y, "FOLIO    /    " + ("CONTINUATION SHEET" if is_continuation_page else "QUESTION & ANSWER BOOKLET"))
    c.setFont("Courier", 8)
    c.drawRightString(right, y, f"TAG:{paper_version}|P{page_number}")
    c.setFillColor(INK)
    y -= 26
    c.setFont("Helvetica-Bold", 17)
    for line in _wrap(exam_title, "Helvetica-Bold", 17, right - left - 104):
        c.drawString(left, y, line)
        y -= 20
    c.setFont("Helvetica-Bold", 10)
    c.drawRightString(right, page_h - 74, f"{format_mark(total_marks).removesuffix('.0')} marks")
    c.setLineWidth(1.1)
    c.setStrokeColor(INK)
    c.line(left, y + 10, right, y + 10)
    y -= 12
    c.setFont("Helvetica", 9.5)
    c.setLineWidth(0.6)
    c.setStrokeColor(MUTED)
    for label, x, end in [("Candidate code", left, left + 198),
                           ("Class", left + 218, left + 325), ("Date", left + 345, right)]:
        c.drawString(x, y, label)
        c.line(x + c.stringWidth(label, "Helvetica", 9.5) + 7, y - 1, end, y - 1)
    y -= 19
    c.setFillColor(MUTED)
    c.setFont("Helvetica", 9)
    hint = ("Use one sheet per continued answer. Keep all four corner squares clear."
            if is_continuation_page else
            "Keep the corner squares clear. Write on the lines. Use the last sheet for extra working.")
    c.drawString(left, y, hint)
    c.line(left, 64, right, 64)
    c.setFont("Helvetica", 8.5)
    c.drawString(left, 49, paper_version)
    c.drawCentredString(page_w / 2, 49, "Write your candidate code on every sheet.")
    c.setFont("Helvetica-Bold", 9)
    c.drawRightString(right, 49, f"Page {page_number}")
    c.restoreState()
    return y - 25


def _pt_rect_to_norm_bbox(
    x_pt: float,
    y_bottom_pt: float,
    w_pt: float,
    h_pt: float,
    page_w: float,
    page_h: float,
) -> dict[str, float]:
    """Convert ReportLab bottom-left point rectangle to top-left normalized NormBBox dict."""
    x_norm = round(max(0.0, min(0.999, x_pt / page_w)), 6)
    y_norm = round(max(0.0, min(0.999, 1.0 - (y_bottom_pt + h_pt) / page_h)), 6)
    w_norm = round(max(0.001, min(1.0 - x_norm, w_pt / page_w)), 6)
    h_norm = round(max(0.001, min(1.0 - y_norm, h_pt / page_h)), 6)
    validated = NormBBox(x=x_norm, y=y_norm, w=w_norm, h=h_norm)
    return validated.model_dump()


def render_student_paper_pdf(
    *,
    exam_title: str,
    paper_version: str,
    paper_revision: int,
    capture_mode: CaptureMode,
    total_marks: Decimal,
    choice_groups: list[StudentPrintChoiceGroup],
    questions: list[StudentPrintQuestion],
) -> tuple[bytes, dict[str, Any], int]:
    """Render the student question paper + answer sheet PDF with ZERO answer keys.

    Returns ``(pdf_bytes, template_layout_json, page_count)``.
    """
    buf = io.BytesIO()
    page_w, page_h = A4
    c = canvas.Canvas(buf, pagesize=A4, pageCompression=0)
    c.setTitle(f"{exam_title} ({paper_version})")

    left_x = 0.095 * page_w
    right_x = 0.905 * page_w
    content_w = right_x - left_x
    min_y_pt = 0.088 * page_h

    group_map = {cg.group_code: cg for cg in choice_groups}

    page_number = 1
    pages_meta: list[dict[str, Any]] = []
    all_boxes: list[dict[str, Any]] = []
    continuation_boxes: list[dict[str, Any]] = []

    def _start_page(is_cont: bool = False) -> tuple[float, dict[str, Any]]:
        if page_number > 63:
            raise AppError(422, "PAPER_TOO_LONG", "Split this paper into shorter exams. Scan markers support 63 pages including the continuation sheet.")
        y = _draw_student_page_header(
            c,
            page_w=page_w,
            page_h=page_h,
            exam_title=exam_title,
            paper_version=paper_version,
            page_number=page_number,
            total_marks=total_marks,
            capture_mode=capture_mode,
            is_continuation_page=is_cont,
        )
        page_entry: dict[str, Any] = {
            "page_number": page_number,
            "header_tag": f"TAG:{paper_version}|P{page_number}",
            "is_continuation_page": is_cont,
            "fiducials": {k: list(v) for k, v in CANONICAL_FIDUCIALS.items()},
            "boxes": [],
        }
        pages_meta.append(page_entry)
        return y, page_entry

    cur_y, cur_page_meta = _start_page(is_cont=False)

    first_y = cur_y

    def next_page() -> None:
        nonlocal page_number, cur_y, cur_page_meta
        c.showPage()
        page_number += 1
        cur_y, cur_page_meta = _start_page()

    def write_lines(lines: list[str], font: str, size: float, spacing: float) -> None:
        nonlocal cur_y
        for line in lines:
            if cur_y - spacing < min_y_pt:
                next_page()
            c.setFont(font, size)
            c.setFillColor(INK)
            c.drawString(left_x, cur_y, line)
            cur_y -= spacing

    for cg in choice_groups:
        text = f"{cg.group_code}   {cg.title}   /   Answer {cg.required_count} of {cg.total_options} questions."
        write_lines(_wrap(text, "Helvetica-Bold", 10, content_w), "Helvetica-Bold", 10, 14)
        cur_y -= 6

    for q in questions:
        marks_str = format_mark(q.max_marks)
        marks = marks_str.removesuffix(".0")
        label = q.label + (f" ({q.subpart})" if q.subpart else "")
        cg = group_map.get(q.choice_group_code)
        if cg:
            label += f"    /    {cg.group_code}    Choose {cg.required_count} of {cg.total_options}"
        elif not q.is_required:
            label += "    /    Optional"
        headings = _wrap(label, "Helvetica-Bold", 11, content_w - 98)
        prompt_lines = _wrap(q.prompt_text, "Helvetica", 11, content_w)
        rows = min(18, max(3, math.ceil(float(q.max_marks) * 1.6) + 1))
        box_height = LINE_PITCH * rows + 7
        needed = 15 * (len(headings) + len(prompt_lines)) + 6 + box_height
        if cur_y - needed < min_y_pt and cur_y < first_y:
            next_page()
        c.setFont("Helvetica-Bold", 10)
        c.setFillColor(MUTED)
        c.drawRightString(right_x, cur_y, f"{marks} " + ("mark" if q.max_marks == 1 else "marks"))
        write_lines(headings, "Helvetica-Bold", 11, 15)
        cur_y -= 2
        write_lines(prompt_lines, "Helvetica", 11, 15)
        cur_y -= 4
        if cur_y - box_height < min_y_pt:
            next_page()
            write_lines(_wrap(f"{q.label}  /  Answer continued", "Helvetica-Bold", 11, content_w),
                        "Helvetica-Bold", 11, 15)
        answer_box_h = _ruled_area(c, left_x, cur_y, content_w, rows)
        box_y_bottom = cur_y - answer_box_h
        norm_bbox = _pt_rect_to_norm_bbox(
            left_x, box_y_bottom, content_w, answer_box_h, page_w, page_h
        )
        box_entry = {
            "question_label": q.label,
            "writing_lines": rows,
            "exam_question_id": str(q.exam_question_id),
            "page_number": page_number,
            "span_order": 1,
            "norm_bbox": norm_bbox,
            "max_marks": marks_str,
            "is_required": q.is_required,
            "choice_group_code": q.choice_group_code,
        }
        cur_page_meta["boxes"].append(box_entry)
        all_boxes.append(box_entry)

        cur_y = box_y_bottom - 23

    # Always render a dedicated labelled Continuation Sheet page with 4 corner fiducials
    c.showPage()
    page_number += 1
    cont_y, cont_page_meta = _start_page(is_cont=True)

    c.setFont("Helvetica-Bold", 11)
    c.setFillColor(INK)
    c.drawString(left_x, cont_y, "CONTINUATION AREA")
    c.setFont("Helvetica", 10)
    c.drawString(left_x, cont_y - 17, "Write the question number on the first line, then continue your answer below it.")
    cont_box_top = cont_y - 29
    cont_rows = math.floor((cont_box_top - min_y_pt - 7) / LINE_PITCH)
    cont_box_h = _ruled_area(c, left_x, cont_box_top, content_w, cont_rows)
    cont_box_bottom = cont_box_top - cont_box_h

    cont_norm_bbox = _pt_rect_to_norm_bbox(
        left_x, cont_box_bottom, content_w, cont_box_h, page_w, page_h
    )
    cont_entry = {
        "page_number": page_number,
        "label": "CONTINUATION",
        "writing_lines": cont_rows,
        "norm_bbox": cont_norm_bbox,
    }
    cont_page_meta["continuation_box"] = cont_entry
    continuation_boxes.append(cont_entry)

    c.save()
    pdf_bytes = buf.getvalue()

    template_layout = {
        "template_version": TEMPLATE_VERSION,
        "paper_version": paper_version,
        "paper_revision": paper_revision,
        "paper_identity_code": compute_paper_identity_code(paper_version),
        "multi_page": page_number > 1,
        "page_size": "A4",
        "page_width_pt": round(float(page_w), 2),
        "page_height_pt": round(float(page_h), 2),
        "page_count": page_number,
        "fiducials": {k: list(v) for k, v in CANONICAL_FIDUCIALS.items()},
        "pages": pages_meta,
        "boxes": all_boxes,
        "continuation_boxes": continuation_boxes,
    }
    return pdf_bytes, template_layout, page_number


def render_teacher_key_pdf(
    *,
    exam_title: str,
    paper_version: str,
    paper_revision: int,
    total_marks: Decimal,
    choice_groups: list[StudentPrintChoiceGroup],
    items: list[TeacherKeyPrintItem],
) -> tuple[bytes, int]:
    """Render the teacher-only answer key & rubric summary PDF."""
    buf = io.BytesIO()
    page_w, page_h = A4
    c = canvas.Canvas(buf, pagesize=A4, pageCompression=0)
    c.setTitle(f"{exam_title} Teacher Key ({paper_version})")

    left_x = 48.0
    right_x = page_w - 48.0
    content_w = right_x - left_x
    min_y = 54.0
    page_num = 1

    def _draw_header() -> float:
        y = page_h - 46.0
        c.saveState()
        c.setFont("Helvetica-Bold", 13)
        c.setFillColor(colors.black)
        for line in _wrap(f"TEACHER ANSWER KEY SUMMARY - {exam_title}", "Helvetica-Bold", 13, content_w):
            c.drawString(left_x, y, line)
            y -= 16.0
        c.setFont("Helvetica", 9.5)
        c.setFillColor(colors.HexColor("#333333"))
        c.drawString(
            left_x,
            y,
            f"Paper Version: {paper_version} (Rev {paper_revision})  |  "
            f"Total Marks: {format_mark(total_marks)}  |  CONFIDENTIAL",
        )
        y -= 10.0
        c.setStrokeColor(colors.HexColor("#666666"))
        c.line(left_x, y, right_x, y)
        c.setFont("Helvetica", 8)
        c.drawString(left_x, 28.0, f"Teacher Key | {paper_version}")
        c.drawRightString(right_x, 28.0, f"Page {page_num}")
        c.restoreState()
        return y - 18.0

    cur_y = _draw_header()

    def _ensure_space(height_needed: float) -> None:
        nonlocal cur_y, page_num
        if cur_y - height_needed < min_y:
            c.showPage()
            page_num += 1
            cur_y = _draw_header()

    if choice_groups:
        _ensure_space(32.0)
        c.setFont("Helvetica-Bold", 10)
        c.drawString(left_x, cur_y, "Choice Groups:")
        cur_y -= 14.0
        for cg in choice_groups:
            group_text = f"{cg.group_code} ({cg.title})  /  Attempt {cg.required_count} of {cg.total_options} ({cg.selection_policy})"
            for line in _wrap(group_text, "Helvetica", 9, content_w - 10):
                _ensure_space(14)
                c.setFont("Helvetica", 9)
                c.drawString(left_x + 10, cur_y, line)
                cur_y -= 12.0
        cur_y -= 6.0

    for item in items:
        q_head = f"{item.label}"
        if item.subpart:
            q_head = f"{q_head} ({item.subpart})"
        q_head += f"  [Max: {format_mark(item.max_marks)}, Step: {format_mark(item.mark_step)}]"
        if item.choice_group_code:
            q_head += f"  [Choice Group: {item.choice_group_code}]"

        prompt_lines = _wrap(f"Prompt: {item.prompt_text}", "Helvetica", 9, content_w)
        ref_lines = _wrap(f"Reference Answer: {item.reference_text}", "Helvetica", 9, content_w)
        est_h = 20.0 + (len(prompt_lines) + len(ref_lines) + len(item.criteria) + 2) * 12.0
        _ensure_space(min(est_h, 160.0))

        for line in _wrap(q_head, "Helvetica-Bold", 10.5, content_w):
            _ensure_space(16)
            c.setFont("Helvetica-Bold", 10.5)
            c.setFillColor(colors.black)
            c.drawString(left_x, cur_y, line)
            cur_y -= 14.0

        c.setFillColor(INK)
        for line in prompt_lines:
            _ensure_space(14.0)
            c.setFont("Helvetica", 9)
            c.drawString(left_x, cur_y, line)
            cur_y -= 12.0

        _ensure_space(28)
        c.setFont("Helvetica-Bold", 9)
        c.drawString(left_x, cur_y, "Reference Answer:")
        cur_y -= 12.0
        for line in _wrap(item.reference_text, "Helvetica", 9, content_w - 8):
            _ensure_space(14.0)
            c.setFont("Helvetica", 9)
            c.drawString(left_x + 8, cur_y, line)
            cur_y -= 12.0

        _ensure_space(28)
        c.setFont("Helvetica-Bold", 9)
        c.drawString(left_x, cur_y, "Rubric Criteria:")
        cur_y -= 12.0
        for crit in item.criteria:
            crit_text = (
                f"* [{crit.get('id')}] ({crit.get('max_marks')} marks): "
                f"{crit.get('description', '')}"
            )
            alts = crit.get("alternatives") or []
            if alts:
                crit_text += f" | Alternatives: {', '.join(str(a) for a in alts)}"
            for line in _wrap(crit_text, "Helvetica", 8.5, content_w - 10):
                _ensure_space(13.0)
                c.setFont("Helvetica", 8.5)
                c.drawString(left_x + 10, cur_y, line)
                cur_y -= 11.5

        cur_y -= 10.0
        c.setStrokeColor(colors.HexColor("#CCCCCC"))
        c.line(left_x, cur_y + 4, right_x, cur_y + 4)

    c.save()
    return buf.getvalue(), page_num


async def store_generated_pdf(
    session: AsyncSession,
    storage: StorageBackend,
    *,
    school_id: UUID,
    owner_teacher_id: UUID,
    pdf_bytes: bytes,
    page_count: int,
) -> MediaObject:
    """Persist generated PDF directly to final storage and create a READY MediaObject row."""
    media_id = uuid4()
    final_key = f"final/{school_id}/{MediaPurpose.PDF_TEMPLATE.value}/{media_id}.pdf"
    storage.put_bytes(final_key, pdf_bytes, content_type="application/pdf")

    now = datetime.now(timezone.utc)
    media = MediaObject(
        id=media_id,
        school_id=school_id,
        owner_teacher_id=owner_teacher_id,
        purpose=MediaPurpose.PDF_TEMPLATE,
        bucket=storage.bucket_name,
        staging_key=f"staging/{media_id}",
        final_key=final_key,
        claimed_size_bytes=len(pdf_bytes),
        verified_size_bytes=len(pdf_bytes),
        mime_type="application/pdf",
        verified_sha256=hashlib.sha256(pdf_bytes).hexdigest(),
        page_count=page_count,
        lifecycle_state=MediaLifecycleState.READY,
        retention_until=None,
        verified_at=now,
    )
    session.add(media)
    await session.flush()
    return media
