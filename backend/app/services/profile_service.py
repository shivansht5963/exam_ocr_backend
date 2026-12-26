"""Milestone 7 Handwriting Profiles & Consent-Gated Research Export service."""

from __future__ import annotations

import hashlib
import io
import json
import logging
import string
from collections import Counter
from datetime import datetime, timezone
from typing import Any
from uuid import UUID, uuid4

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.pdfgen import canvas
from sqlalchemy import and_, func, or_, select
from sqlalchemy.ext.asyncio import AsyncSession

from backend.app.config import Settings, get_settings
from backend.app.core.errors import AppError
from backend.app.schemas.common import decode_cursor
from backend.app.db.models import (
    AIJob,
    CaptureSheet,
    CharacterSample,
    Consent,
    Enrolment,
    HandwritingProfile,
    MediaObject,
    ResearchExport,
    School,
    Student,
    Teacher,
    TeacherClass,
    WritingSample,
)
from backend.app.schemas.profiles import (
    CaptureSheetCreateRequest,
    CaptureSheetResponse,
    CharacterSampleCreateRequest,
    CharacterSamplePatchRequest,
    CharacterSampleResponse,
    HandwritingProfileResponse,
    ResearchExportCreateRequest,
    ResearchExportResponse,
    WritingSampleCreateRequest,
    WritingSampleResponse,
    WritingSampleVerifyRequest,
)
from backend.app.services.audit_service import write_audit_log
from backend.app.services.auth_service import get_assigned_class_ids, verify_class_access
from backend.app.services.job_service import (
    enqueue_job,
    register_job_fail_handler,
    register_job_result_handler,
)
from backend.app.services.storage_service import StorageBackend, get_storage_backend
from shared.grading_validator import assert_no_forbidden_grading_fields
from shared.schemas import (
    ConsentPurpose,
    GridSliceResultPayload,
    JobStatus,
    MediaLifecycleState,
    MediaPurpose,
    OcrResultPayload,
    TargetQueue,
    TaskKind,
    UserRole,
)

logger = logging.getLogger(__name__)

# Canonical 186-box grid constants matching worker/grid_slicer.py (no cv2 dependency in backend/)
GRID_TEMPLATE_VERSION = "grid-v1"
GRID_SAMPLES_PER_CHAR = 3
GRID_CHARS_PER_ROW = 4
GRID_ORIGIN_X = 0.08
GRID_ORIGIN_Y = 0.09
GRID_CELL_W = 0.056
GRID_CELL_H = 0.044
GRID_SAMPLE_GAP_X = 0.008
GRID_GROUP_GAP_X = 0.030
GRID_ROW_GAP_Y = 0.009

CANONICAL_FIDUCIALS: dict[str, tuple[float, float]] = {
    "tl": (0.05, 0.05),
    "tr": (0.95, 0.05),
    "br": (0.95, 0.95),
    "bl": (0.05, 0.95),
}
FIDUCIAL_SIZE_PT = 22.0


def _ensure_aware_utc(dt: datetime) -> datetime:
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def _parse_uuid(value: Any) -> UUID | None:
    if value is None:
        return None
    if isinstance(value, UUID):
        return value
    try:
        return UUID(str(value))
    except (ValueError, TypeError):
        return None


def _iter_canonical_characters() -> list[tuple[str, str]]:
    chars: list[tuple[str, str]] = []
    for ch in string.ascii_uppercase:
        chars.append((ch, "UPPER"))
    for ch in string.ascii_lowercase:
        chars.append((ch, "LOWER"))
    for ch in string.digits:
        chars.append((ch, "DIGIT"))
    return chars


def _build_grid_cell_definitions() -> list[dict[str, Any]]:
    cells: list[dict[str, Any]] = []
    chars = _iter_canonical_characters()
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


def _category_for_char(label: str) -> str:
    if len(label) == 1 and label.isupper():
        return "UPPER"
    if len(label) == 1 and label.islower():
        return "LOWER"
    if len(label) == 1 and label.isdigit():
        return "DIGIT"
    return "UPPER"


async def _verify_student_access(
    db: AsyncSession,
    *,
    school_id: UUID,
    teacher: Teacher,
    student_id: UUID,
) -> Student:
    student = await db.scalar(
        select(Student).where(
            Student.school_id == school_id,
            Student.id == student_id,
        )
    )
    if student is None:
        raise AppError(404, "STUDENT_NOT_FOUND", "Student not found.")

    match = await db.scalar(
        select(Enrolment.id)
        .join(
            TeacherClass,
            (TeacherClass.school_id == Enrolment.school_id)
            & (TeacherClass.class_id == Enrolment.class_id),
        )
        .where(
            Enrolment.school_id == school_id,
            Enrolment.student_id == student_id,
            TeacherClass.teacher_id == teacher.id,
        )
        .limit(1)
    )
    if match is None:
        raise AppError(
            403,
            "STUDENT_ACCESS_DENIED",
            "You are not assigned to this student's class.",
        )
    return student


def _to_capture_sheet_response(
    sheet: CaptureSheet, *, job_id: UUID | None = None
) -> CaptureSheetResponse:
    return CaptureSheetResponse(
        id=sheet.id,
        school_id=sheet.school_id,
        student_id=sheet.student_id,
        template_version=sheet.template_version,
        sheet_code=sheet.sheet_code,
        source_media_id=sheet.source_media_id,
        status=sheet.status,
        alignment_json=sheet.alignment_json,
        job_id=job_id,
        created_by_teacher_id=sheet.created_by_teacher_id,
        created_at=sheet.created_at,
    )


def _to_character_sample_response(sample: CharacterSample) -> CharacterSampleResponse:
    return CharacterSampleResponse(
        id=sample.id,
        school_id=sample.school_id,
        capture_sheet_id=sample.capture_sheet_id,
        student_id=sample.student_id,
        char_label=sample.char_label,
        char_category=sample.char_category,
        sample_index=sample.sample_index,
        crop_media_id=sample.crop_media_id,
        bbox_json=sample.bbox_json,
        quality_score=sample.quality_score,
        ink_ratio=sample.ink_ratio,
        sharpness=sample.sharpness,
        flags=list(sample.flags_json or []),
        is_accepted=sample.is_accepted,
        reviewer_teacher_id=sample.reviewer_teacher_id,
        rejection_reason=sample.rejection_reason,
        created_at=sample.created_at,
        reviewed_at=sample.reviewed_at,
    )


def _to_writing_sample_response(
    ws: WritingSample, *, job_id: UUID | None = None, access_url: str | None = None
) -> WritingSampleResponse:
    return WritingSampleResponse(
        id=ws.id,
        school_id=ws.school_id,
        student_id=ws.student_id,
        prompt_text=ws.prompt_text,
        source_media_id=ws.source_media_id,
        ocr_text=ws.ocr_text,
        verified_text=ws.verified_text,
        word_count=ws.word_count,
        line_count=ws.line_count,
        cer=ws.cer,
        confusion_pairs=list(ws.confusion_pairs_json or []),
        is_verified=ws.is_verified,
        verified_by_teacher_id=ws.verified_by_teacher_id,
        job_id=job_id,
        access_url=access_url,
        created_at=ws.created_at,
        verified_at=ws.verified_at,
    )


def _render_186_grid_pdf_bytes(*, sheet_code: str, template_version: str) -> bytes:
    """Render the zero-PII 186-box calibration sheet PDF with 4 corner fiducials."""
    buf = io.BytesIO()
    page_w, page_h = A4
    c = canvas.Canvas(buf, pagesize=A4, pageCompression=0)
    c.setTitle(f"Calibration Grid {sheet_code}")

    # 4 corner registration fiducials (22x22 pt black squares)
    half = FIDUCIAL_SIZE_PT / 2.0
    c.saveState()
    c.setFillColor(colors.black)
    c.setStrokeColor(colors.black)
    for fx, fy in CANONICAL_FIDUCIALS.values():
        cx = fx * page_w
        cy = (1.0 - fy) * page_h
        c.rect(cx - half, cy - half, FIDUCIAL_SIZE_PT, FIDUCIAL_SIZE_PT, stroke=0, fill=1)
    c.restoreState()

    # Non-PII opaque header
    c.saveState()
    c.setFont("Helvetica-Bold", 11)
    c.setFillColor(colors.black)
    c.drawString(0.08 * page_w, page_h * (1.0 - 0.055), "HANDWRITING CALIBRATION GRID (186 BOXES)")
    c.setFont("Helvetica", 8.5)
    c.setFillColor(colors.HexColor("#333333"))
    c.drawRightString(
        0.91 * page_w,
        page_h * (1.0 - 0.055),
        f"Sheet: {sheet_code}  |  Template: {template_version}",
    )
    c.restoreState()

    # Draw 186 boxes matching worker/grid_slicer.py canonical coordinates
    cells = _build_grid_cell_definitions()
    c.saveState()
    for cell in cells:
        nb = cell["norm_bbox"]
        x_pt = nb["x"] * page_w
        w_pt = nb["w"] * page_w
        h_pt = nb["h"] * page_h
        y_bottom_pt = (1.0 - (nb["y"] + nb["h"])) * page_h

        c.setStrokeColor(colors.HexColor("#555555"))
        c.setLineWidth(0.75)
        c.rect(x_pt, y_bottom_pt, w_pt, h_pt, stroke=1, fill=0)

        if cell["sample_index"] == 1:
            c.setFont("Helvetica-Bold", 7.5)
            c.setFillColor(colors.HexColor("#222222"))
            c.drawString(x_pt - 12.0, y_bottom_pt + h_pt * 0.35, cell["char_label"])

    c.setFont("Helvetica", 7.5)
    c.setFillColor(colors.HexColor("#555555"))
    c.drawString(
        0.08 * page_w,
        0.045 * page_h,
        f"Sheet Code: {sheet_code} | 26 Upper + 26 Lower + 10 Digits x 3 = 186 Calibration Boxes",
    )
    c.restoreState()
    c.save()
    return buf.getvalue()


async def generate_grid_template_pdf(
    db: AsyncSession,
    *,
    school_id: UUID,
    teacher: Teacher,
    student_id: UUID,
    request_id: str,
) -> tuple[bytes, CaptureSheet]:
    """Create a CaptureSheet(GENERATED) row and render the 186-box calibration PDF with zero PII."""
    await _verify_student_access(
        db, school_id=school_id, teacher=teacher, student_id=student_id
    )

    sheet_code = f"CS-{uuid4().hex[:12].upper()}"
    cells_meta = _build_grid_cell_definitions()
    alignment_layout = {
        "template_version": GRID_TEMPLATE_VERSION,
        "fiducials": {k: list(v) for k, v in CANONICAL_FIDUCIALS.items()},
        "cell_count": len(cells_meta),
        "cells": cells_meta,
    }
    pdf_bytes = _render_186_grid_pdf_bytes(
        sheet_code=sheet_code, template_version=GRID_TEMPLATE_VERSION
    )

    sheet = CaptureSheet(
        school_id=school_id,
        student_id=student_id,
        template_version=GRID_TEMPLATE_VERSION,
        sheet_code=sheet_code,
        source_media_id=None,
        status="GENERATED",
        alignment_json=alignment_layout,
        created_by_teacher_id=teacher.id,
    )
    db.add(sheet)
    await db.flush()

    await write_audit_log(
        db,
        school_id=school_id,
        actor_type="TEACHER",
        actor_id=teacher.id,
        action="CAPTURE_SHEET_GENERATED",
        resource_type="capture_sheets",
        resource_id=sheet.id,
        request_id=request_id,
        metadata={"student_id": str(student_id), "sheet_code": sheet_code},
    )
    await db.commit()
    await db.refresh(sheet)
    return pdf_bytes, sheet


async def attach_capture_sheet(
    db: AsyncSession,
    *,
    school_id: UUID,
    teacher: Teacher,
    student_id: UUID,
    payload: CaptureSheetCreateRequest,
    request_id: str,
) -> CaptureSheetResponse:
    """Link verified READY media upload + sheet_code and enqueue SLICE_CAPTURE_GRID (CPU_LOCAL)."""
    await _verify_student_access(
        db, school_id=school_id, teacher=teacher, student_id=student_id
    )

    sheet = await db.scalar(
        select(CaptureSheet).where(
            CaptureSheet.school_id == school_id,
            CaptureSheet.sheet_code == payload.sheet_code.strip(),
        )
    )
    if sheet is None:
        raise AppError(404, "CAPTURE_SHEET_NOT_FOUND", "Capture sheet with this sheet_code was not found.")
    if sheet.student_id != student_id:
        raise AppError(
            409,
            "CAPTURE_SHEET_STUDENT_MISMATCH",
            "Capture sheet belongs to a different student.",
        )

    media = await db.scalar(
        select(MediaObject).where(
            MediaObject.school_id == school_id,
            MediaObject.id == payload.media_id,
        )
    )
    if media is None:
        raise AppError(404, "MEDIA_NOT_FOUND", "Uploaded media object not found.")
    if media.owner_teacher_id != teacher.id and teacher.role != UserRole.SCHOOL_ADMIN:
        raise AppError(403, "MEDIA_ACCESS_DENIED", "You do not own this media object.")
    if media.lifecycle_state != MediaLifecycleState.READY:
        raise AppError(
            409,
            "MEDIA_NOT_READY",
            f"Media is in state {media.lifecycle_state.value}; must be READY.",
        )

    sheet.source_media_id = media.id
    sheet.status = "UPLOADED"

    job = await enqueue_job(
        db,
        school_id=school_id,
        kind=TaskKind.SLICE_CAPTURE_GRID,
        target_queue=TargetQueue.CPU_LOCAL,
        idempotency_key=f"slice_grid:{sheet.id}:{media.id}",
        target_entity_type="capture_sheets",
        target_entity_id=sheet.id,
        target_revision=1,
        payload={
            "capture_sheet_id": str(sheet.id),
            "student_id": str(student_id),
            "source_media_id": str(media.id),
            "media_id": str(media.id),
            "template_layout": sheet.alignment_json,
            "key_prefix": f"final/{school_id}/{MediaPurpose.CHARACTER_SAMPLE.value}/{sheet.id}",
        },
        priority=6,
    )

    await write_audit_log(
        db,
        school_id=school_id,
        actor_type="TEACHER",
        actor_id=teacher.id,
        action="CAPTURE_SHEET_ATTACHED",
        resource_type="capture_sheets",
        resource_id=sheet.id,
        request_id=request_id,
        metadata={"student_id": str(student_id), "job_id": str(job.id)},
    )
    await db.commit()
    await db.refresh(sheet)
    return _to_capture_sheet_response(sheet, job_id=job.id)


async def _recompute_student_profile(
    session: AsyncSession,
    *,
    school_id: UUID,
    student_id: UUID,
    settings: Settings | None = None,
) -> HandwritingProfile:
    """Recompute label coverage, common confusions, mean CER, and writing style summary."""
    cfg = settings or session.info.get("settings") or get_settings()

    samples = list(
        (
            await session.scalars(
                select(CharacterSample).where(
                    CharacterSample.school_id == school_id,
                    CharacterSample.student_id == student_id,
                )
            )
        ).all()
    )
    total_samples = len(samples)
    non_empty_samples = [
        s for s in samples if "EMPTY" not in list(s.flags_json or [])
    ]
    accepted_samples = [s for s in samples if s.is_accepted is True]
    rejected_samples = [s for s in samples if s.is_accepted is False]

    distinct_labels_total = {s.char_label for s in non_empty_samples}
    distinct_labels_accepted = {s.char_label for s in accepted_samples}

    by_category: dict[str, dict[str, int]] = {
        "UPPER": {"samples": 0, "accepted": 0, "distinct_labels": 0},
        "LOWER": {"samples": 0, "accepted": 0, "distinct_labels": 0},
        "DIGIT": {"samples": 0, "accepted": 0, "distinct_labels": 0},
    }
    cat_labels: dict[str, set[str]] = {"UPPER": set(), "LOWER": set(), "DIGIT": set()}
    for s in samples:
        cat = s.char_category if s.char_category in by_category else _category_for_char(s.char_label)
        if "EMPTY" not in list(s.flags_json or []):
            by_category[cat]["samples"] += 1
            cat_labels[cat].add(s.char_label)
        if s.is_accepted is True:
            by_category[cat]["accepted"] += 1
    for cat in by_category:
        by_category[cat]["distinct_labels"] = len(cat_labels[cat])

    label_coverage = {
        "expected_total_boxes": 186,
        "expected_unique_labels": 62,
        "total_samples": total_samples,
        "non_empty_samples": len(non_empty_samples),
        "accepted_samples": len(accepted_samples),
        "rejected_samples": len(rejected_samples),
        "covered_unique_labels": len(distinct_labels_total),
        "accepted_unique_labels": len(distinct_labels_accepted),
        "coverage_ratio": round(len(distinct_labels_total) / 62.0, 4),
        "by_category": by_category,
    }

    writing_samples = list(
        (
            await session.scalars(
                select(WritingSample)
                .where(
                    WritingSample.school_id == school_id,
                    WritingSample.student_id == student_id,
                )
                .order_by(WritingSample.created_at.asc())
            )
        ).all()
    )
    verified_ws = [ws for ws in writing_samples if ws.is_verified]
    cer_values = [ws.cer for ws in verified_ws if ws.cer is not None]
    mean_cer = round(sum(cer_values) / len(cer_values), 4) if cer_values else None

    confusion_counter: dict[tuple[str, str, str], int] = Counter()
    for ws in verified_ws:
        for pair in list(ws.confusion_pairs_json or []):
            if not isinstance(pair, dict):
                continue
            ocr_ch = str(pair.get("ocr", ""))
            act_ch = str(pair.get("actual", ""))
            kind = str(pair.get("kind", "digraph" if len(ocr_ch) > 1 or len(act_ch) > 1 else "char"))
            cnt = int(pair.get("count", 1))
            if ocr_ch or act_ch:
                confusion_counter[(ocr_ch, act_ch, kind)] += cnt

    common_confusions = [
        {"ocr": k[0], "actual": k[1], "kind": k[2], "count": cnt}
        for k, cnt in sorted(
            confusion_counter.items(), key=lambda kv: (-kv[1], kv[0][0], kv[0][1])
        )[:25]
    ]

    summary_text: str | None = None
    if cfg.CLOUD_AI_ENABLED and verified_ws:
        try:
            from backend.app.services.groq_client import GroqClient
        except ImportError:
            GroqClient = None  # type: ignore[assignment,misc]

        if GroqClient is not None:
            student = await session.scalar(
                select(Student).where(Student.school_id == school_id, Student.id == student_id)
            )
            school = await session.scalar(select(School).where(School.id == school_id))
            enrols = list(
                (
                    await session.scalars(
                        select(Enrolment.roll_number).where(
                            Enrolment.school_id == school_id, Enrolment.student_id == student_id
                        )
                    )
                ).all()
            )
            forbidden: list[str] = []
            if student:
                forbidden.extend([student.display_name, student.school_record_id])
            if school:
                forbidden.append(school.name)
            forbidden.extend(
                [r for r in enrols if not str(r).strip().isdigit() or len(str(r).strip()) >= 5]
            )

            anon_samples = [
                {
                    "word_count": ws.word_count,
                    "line_count": ws.line_count,
                    "cer": ws.cer,
                }
                for ws in verified_ws
            ]
            try:
                client = GroqClient(cfg)
                summary_text = await client.summarize_writing_profile(
                    verified_samples=anon_samples,
                    confusion_pairs=common_confusions,
                    forbidden_values=forbidden,
                )
            except Exception as exc:
                logger.warning("Cloud AI summarize_writing_profile failed, using deterministic fallback: %s", exc)
                summary_text = None

    if not summary_text:
        top_desc = ", ".join(
            f"{c['ocr']}->{c['actual']} ({c['count']})" for c in common_confusions[:5]
        )
        cer_desc = f"{mean_cer:.4f}" if mean_cer is not None else "N/A"
        summary_text = (
            f"Captured {len(non_empty_samples)}/186 calibration samples "
            f"({len(distinct_labels_total)}/62 unique characters); "
            f"{len(verified_ws)} verified writing sample(s), mean OCR CER {cer_desc}."
            + (f" Top confusions: {top_desc}." if top_desc else "")
        )

    profile = await session.scalar(
        select(HandwritingProfile).where(
            HandwritingProfile.school_id == school_id,
            HandwritingProfile.student_id == student_id,
        )
    )
    now = datetime.now(timezone.utc)
    if profile is None:
        profile = HandwritingProfile(
            school_id=school_id,
            student_id=student_id,
            label_coverage_json=label_coverage,
            common_confusions_json=common_confusions,
            writing_style_summary=summary_text,
            mean_ocr_cer=mean_cer,
            updated_at=now,
        )
        session.add(profile)
    else:
        profile.label_coverage_json = label_coverage
        profile.common_confusions_json = common_confusions
        profile.writing_style_summary = summary_text
        profile.mean_ocr_cer = mean_cer
        profile.updated_at = now
    await session.flush()
    return profile


async def list_character_samples(
    db: AsyncSession,
    *,
    school_id: UUID,
    teacher: Teacher,
    student_id: UUID,
    capture_sheet_id: UUID | None = None,
) -> list[CharacterSampleResponse]:
    await _verify_student_access(
        db, school_id=school_id, teacher=teacher, student_id=student_id
    )
    stmt = select(CharacterSample).where(
        CharacterSample.school_id == school_id,
        CharacterSample.student_id == student_id,
    )
    if capture_sheet_id is not None:
        stmt = stmt.where(CharacterSample.capture_sheet_id == capture_sheet_id)
    stmt = stmt.order_by(
        CharacterSample.char_category.asc(),
        CharacterSample.char_label.asc(),
        CharacterSample.sample_index.asc(),
    )
    rows = list((await db.scalars(stmt)).all())
    return [_to_character_sample_response(s) for s in rows]


async def create_character_sample(
    db: AsyncSession,
    *,
    school_id: UUID,
    teacher: Teacher,
    student_id: UUID,
    payload: CharacterSampleCreateRequest,
    settings: Settings | None = None,
    request_id: str,
) -> CharacterSampleResponse:
    await _verify_student_access(
        db, school_id=school_id, teacher=teacher, student_id=student_id
    )
    sheet = await db.scalar(
        select(CaptureSheet).where(
            CaptureSheet.school_id == school_id,
            CaptureSheet.id == payload.capture_sheet_id,
        )
    )
    if sheet is None:
        raise AppError(404, "CAPTURE_SHEET_NOT_FOUND", "Capture sheet not found.")
    if sheet.student_id != student_id:
        raise AppError(409, "CAPTURE_SHEET_STUDENT_MISMATCH", "Capture sheet belongs to another student.")

    if payload.crop_media_id is not None:
        media = await db.scalar(
            select(MediaObject).where(
                MediaObject.school_id == school_id,
                MediaObject.id == payload.crop_media_id,
            )
        )
        if media is None or media.lifecycle_state != MediaLifecycleState.READY:
            raise AppError(409, "MEDIA_NOT_READY", "Crop media must exist and be READY.")

    existing = await db.scalar(
        select(CharacterSample).where(
            CharacterSample.capture_sheet_id == sheet.id,
            CharacterSample.char_label == payload.char_label,
            CharacterSample.sample_index == payload.sample_index,
        )
    )
    if existing is not None:
        raise AppError(
            409,
            "CHARACTER_SAMPLE_EXISTS",
            f"Sample {payload.char_label}#{payload.sample_index} already exists on this sheet.",
        )

    sample = CharacterSample(
        school_id=school_id,
        capture_sheet_id=sheet.id,
        student_id=student_id,
        char_label=payload.char_label,
        char_category=payload.char_category,
        sample_index=payload.sample_index,
        crop_media_id=payload.crop_media_id,
        bbox_json=payload.bbox_json,
        quality_score=payload.quality_score,
        ink_ratio=payload.ink_ratio,
        sharpness=payload.sharpness,
        flags_json=payload.flags or [],
    )
    db.add(sample)
    await db.flush()

    await _recompute_student_profile(
        db, school_id=school_id, student_id=student_id, settings=settings
    )
    await write_audit_log(
        db,
        school_id=school_id,
        actor_type="TEACHER",
        actor_id=teacher.id,
        action="CHARACTER_SAMPLE_CREATE",
        resource_type="character_samples",
        resource_id=sample.id,
        request_id=request_id,
        metadata={"student_id": str(student_id), "char_label": sample.char_label},
    )
    await db.commit()
    await db.refresh(sample)
    return _to_character_sample_response(sample)


async def patch_character_sample(
    db: AsyncSession,
    *,
    school_id: UUID,
    teacher: Teacher,
    sample_id: UUID,
    payload: CharacterSamplePatchRequest,
    settings: Settings | None = None,
    request_id: str,
) -> CharacterSampleResponse:
    sample = await db.scalar(
        select(CharacterSample).where(
            CharacterSample.school_id == school_id,
            CharacterSample.id == sample_id,
        )
    )
    if sample is None:
        raise AppError(404, "CHARACTER_SAMPLE_NOT_FOUND", "Character sample not found.")

    await _verify_student_access(
        db, school_id=school_id, teacher=teacher, student_id=sample.student_id
    )

    new_lbl = sample.char_label
    if payload.char_label is not None:
        new_lbl = payload.char_label.strip()
        if not new_lbl:
            raise AppError(422, "INVALID_CHAR_LABEL", "char_label must not be blank.")

    requested_idx = payload.sample_index
    target_idx = requested_idx if requested_idx is not None else sample.sample_index

    if new_lbl != sample.char_label or target_idx != sample.sample_index:
        conflict = await db.scalar(
            select(CharacterSample.id).where(
                CharacterSample.capture_sheet_id == sample.capture_sheet_id,
                CharacterSample.char_label == new_lbl,
                CharacterSample.sample_index == target_idx,
                CharacterSample.id != sample.id,
            )
        )
        if conflict is not None:
            if requested_idx is not None:
                raise AppError(
                    409,
                    "CHARACTER_SAMPLE_EXISTS",
                    f"Another sample already exists for {new_lbl}#{target_idx}.",
                )
            max_idx = await db.scalar(
                select(func.max(CharacterSample.sample_index)).where(
                    CharacterSample.capture_sheet_id == sample.capture_sheet_id,
                    CharacterSample.char_label == new_lbl,
                )
            )
            target_idx = int(max_idx or 0) + 1
        sample.char_label = new_lbl
        sample.char_category = _category_for_char(new_lbl)
        sample.sample_index = target_idx

    if payload.is_accepted is not None:
        sample.is_accepted = payload.is_accepted
    if payload.rejection_reason is not None:
        sample.rejection_reason = payload.rejection_reason.strip()
    elif payload.is_accepted is True:
        sample.rejection_reason = None

    sample.reviewer_teacher_id = teacher.id
    sample.reviewed_at = datetime.now(timezone.utc)
    await db.flush()

    await _recompute_student_profile(
        db, school_id=school_id, student_id=sample.student_id, settings=settings
    )
    await write_audit_log(
        db,
        school_id=school_id,
        actor_type="TEACHER",
        actor_id=teacher.id,
        action="CHARACTER_SAMPLE_PATCH",
        resource_type="character_samples",
        resource_id=sample.id,
        request_id=request_id,
        metadata={
            "is_accepted": sample.is_accepted,
            "char_label": sample.char_label,
        },
    )
    await db.commit()
    await db.refresh(sample)
    return _to_character_sample_response(sample)


async def list_writing_samples(
    db: AsyncSession,
    storage: StorageBackend,
    *,
    school_id: UUID,
    teacher: Teacher,
    student_id: UUID,
    is_verified: bool | None = None,
    cursor: str | None = None,
    limit: int = 50,
    settings: Settings | None = None,
) -> list[WritingSampleResponse]:
    await _verify_student_access(
        db, school_id=school_id, teacher=teacher, student_id=student_id
    )
    stmt = select(WritingSample).where(
        WritingSample.school_id == school_id,
        WritingSample.student_id == student_id,
    )
    if is_verified is not None:
        stmt = stmt.where(WritingSample.is_verified.is_(is_verified))
    if cursor:
        ts, wid = decode_cursor(cursor)
        stmt = stmt.where(
            or_(
                WritingSample.created_at < ts,
                and_(WritingSample.created_at == ts, WritingSample.id < wid),
            )
        )
    stmt = stmt.order_by(WritingSample.created_at.desc(), WritingSample.id.desc()).limit(limit)
    rows = list((await db.scalars(stmt)).all())
    if not rows:
        return []

    cfg = settings or get_settings()
    ttl = cfg.PRESIGN_TTL_SECONDS
    media_ids = list({ws.source_media_id for ws in rows})
    media_by_id: dict[UUID, MediaObject] = {}
    if media_ids:
        m_rows = (
            await db.scalars(
                select(MediaObject).where(
                    MediaObject.school_id == school_id,
                    MediaObject.id.in_(media_ids),
                )
            )
        ).all()
        media_by_id = {m.id: m for m in m_rows}

    ws_ids = [ws.id for ws in rows]
    active_job_by_ws: dict[UUID, UUID] = {}
    job_rows = (
        await db.scalars(
            select(AIJob)
            .where(
                AIJob.school_id == school_id,
                AIJob.kind == TaskKind.OCR_WRITING_SAMPLE,
                AIJob.target_entity_id.in_(ws_ids),
                AIJob.status.in_((JobStatus.QUEUED, JobStatus.CLAIMED, JobStatus.RUNNING)),
            )
            .order_by(AIJob.created_at.desc())
        )
    ).all()
    for job in job_rows:
        if job.target_entity_id is not None and job.target_entity_id not in active_job_by_ws:
            active_job_by_ws[job.target_entity_id] = job.id

    items: list[WritingSampleResponse] = []
    for ws in rows:
        media = media_by_id.get(ws.source_media_id)
        access_url = (
            storage.presign_get(media.final_key, expires_in=ttl)
            if media and media.lifecycle_state == MediaLifecycleState.READY and media.final_key
            else None
        )
        items.append(
            _to_writing_sample_response(
                ws,
                job_id=active_job_by_ws.get(ws.id),
                access_url=access_url,
            )
        )
    return items


async def create_writing_sample(
    db: AsyncSession,
    *,
    school_id: UUID,
    teacher: Teacher,
    student_id: UUID,
    payload: WritingSampleCreateRequest,
    request_id: str,
) -> WritingSampleResponse:
    await _verify_student_access(
        db, school_id=school_id, teacher=teacher, student_id=student_id
    )

    media = await db.scalar(
        select(MediaObject).where(
            MediaObject.school_id == school_id,
            MediaObject.id == payload.media_id,
        )
    )
    if media is None:
        raise AppError(404, "MEDIA_NOT_FOUND", "Media object not found.")
    if media.owner_teacher_id != teacher.id and teacher.role != UserRole.SCHOOL_ADMIN:
        raise AppError(403, "MEDIA_ACCESS_DENIED", "You do not own this media object.")
    if media.lifecycle_state != MediaLifecycleState.READY:
        raise AppError(
            409,
            "MEDIA_NOT_READY",
            f"Media is in state {media.lifecycle_state.value}; must be READY.",
        )

    ws = WritingSample(
        school_id=school_id,
        student_id=student_id,
        prompt_text=payload.prompt_text.strip(),
        source_media_id=media.id,
        is_verified=False,
    )
    db.add(ws)
    await db.flush()

    job = await enqueue_job(
        db,
        school_id=school_id,
        kind=TaskKind.OCR_WRITING_SAMPLE,
        target_queue=TargetQueue.KAGGLE_GPU,
        idempotency_key=f"ocr_ws:{ws.id}",
        target_entity_type="writing_samples",
        target_entity_id=ws.id,
        target_revision=1,
        payload={
            "writing_sample_id": str(ws.id),
            "student_id": str(student_id),
            "source_media_id": str(media.id),
            "media_id": str(media.id),
        },
        priority=5,
    )

    await write_audit_log(
        db,
        school_id=school_id,
        actor_type="TEACHER",
        actor_id=teacher.id,
        action="WRITING_SAMPLE_CREATED",
        resource_type="writing_samples",
        resource_id=ws.id,
        request_id=request_id,
        metadata={"student_id": str(student_id), "job_id": str(job.id)},
    )
    await db.commit()
    await db.refresh(ws)
    return _to_writing_sample_response(ws, job_id=job.id)


def compute_cer_and_confusions(
    ocr_text: str | None, verified_text: str
) -> tuple[float, list[dict[str, Any]]]:
    """Compute character error rate (CER) and character/digraph confusion pairs via Levenshtein alignment."""
    ref = verified_text or ""
    pred = ocr_text or ""
    if not ref and not pred:
        return 0.0, []
    if not pred:
        return 1.0, []

    n, m = len(pred), len(ref)
    dp = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1):
        dp[i][0] = i
    for j in range(m + 1):
        dp[0][j] = j

    for i in range(1, n + 1):
        pi = pred[i - 1]
        row_i = dp[i]
        row_prev = dp[i - 1]
        for j in range(1, m + 1):
            cost = 0 if pi == ref[j - 1] else 1
            row_i[j] = min(
                row_prev[j] + 1,      # deletion from pred
                row_i[j - 1] + 1,     # insertion into pred
                row_prev[j - 1] + cost,  # match/sub
            )

    edit_dist = dp[n][m]
    cer = round(edit_dist / max(1, len(ref)), 4)

    # Backtrace operations
    ops: list[tuple[str, str, str]] = []
    i, j = n, m
    while i > 0 or j > 0:
        if i > 0 and j > 0 and dp[i][j] == dp[i - 1][j - 1] + (0 if pred[i - 1] == ref[j - 1] else 1):
            op = "match" if pred[i - 1] == ref[j - 1] else "sub"
            ops.append((op, pred[i - 1], ref[j - 1]))
            i -= 1
            j -= 1
        elif i > 0 and dp[i][j] == dp[i - 1][j] + 1:
            ops.append(("del", pred[i - 1], ""))
            i -= 1
        else:
            ops.append(("ins", "", ref[j - 1]))
            j -= 1
    ops.reverse()

    pair_counts: Counter[tuple[str, str, str]] = Counter()
    idx = 0
    while idx < len(ops):
        op, p_ch, r_ch = ops[idx]
        if op == "match":
            idx += 1
            continue

        # Group contiguous non-match ops (up to length 2) to capture digraph confusions like rn->m, cl->d
        if idx + 1 < len(ops) and ops[idx + 1][0] != "match":
            p_seq = p_ch + ops[idx + 1][1]
            r_seq = r_ch + ops[idx + 1][2]
            if p_seq.strip() and r_seq.strip() and p_seq != r_seq:
                kind = "digraph" if (len(p_seq) > 1 or len(r_seq) > 1) else "char"
                pair_counts[(p_seq, r_seq, kind)] += 1
                idx += 2
                continue

        if op == "sub" and p_ch.strip() and r_ch.strip():
            pair_counts[(p_ch, r_ch, "char")] += 1
        idx += 1

    confusions = [
        {"ocr": p, "actual": r, "kind": k, "count": c}
        for (p, r, k), c in sorted(
            pair_counts.items(), key=lambda kv: (-kv[1], kv[0][0], kv[0][1])
        )
    ]
    return cer, confusions


async def verify_writing_sample(
    db: AsyncSession,
    *,
    school_id: UUID,
    teacher: Teacher,
    writing_sample_id: UUID,
    payload: WritingSampleVerifyRequest,
    settings: Settings,
    request_id: str,
) -> WritingSampleResponse:
    ws = await db.scalar(
        select(WritingSample).where(
            WritingSample.school_id == school_id,
            WritingSample.id == writing_sample_id,
        )
    )
    if ws is None:
        raise AppError(404, "WRITING_SAMPLE_NOT_FOUND", "Writing sample not found.")

    await _verify_student_access(
        db, school_id=school_id, teacher=teacher, student_id=ws.student_id
    )

    verified_text = payload.verified_text.strip()
    word_count = len(verified_text.split())
    non_empty_lines = [ln for ln in verified_text.splitlines() if ln.strip()]
    line_count = len(non_empty_lines) if non_empty_lines else (1 if verified_text else 0)
    cer, confusions = compute_cer_and_confusions(ws.ocr_text, verified_text)

    now = datetime.now(timezone.utc)
    ws.verified_text = verified_text
    ws.word_count = word_count
    ws.line_count = line_count
    ws.cer = cer
    ws.confusion_pairs_json = confusions
    ws.is_verified = True
    ws.verified_by_teacher_id = teacher.id
    ws.verified_at = now
    await db.flush()

    await _recompute_student_profile(
        db, school_id=school_id, student_id=ws.student_id, settings=settings
    )
    await write_audit_log(
        db,
        school_id=school_id,
        actor_type="TEACHER",
        actor_id=teacher.id,
        action="WRITING_SAMPLE_VERIFIED",
        resource_type="writing_samples",
        resource_id=ws.id,
        request_id=request_id,
        metadata={
            "student_id": str(ws.student_id),
            "word_count": word_count,
            "line_count": line_count,
            "cer": cer,
            "confusion_pair_count": len(confusions),
        },
    )
    await db.commit()
    await db.refresh(ws)
    return _to_writing_sample_response(ws)


async def get_student_profile(
    db: AsyncSession,
    *,
    school_id: UUID,
    teacher: Teacher,
    student_id: UUID,
    settings: Settings,
) -> HandwritingProfileResponse:
    await _verify_student_access(
        db, school_id=school_id, teacher=teacher, student_id=student_id
    )
    profile = await db.scalar(
        select(HandwritingProfile).where(
            HandwritingProfile.school_id == school_id,
            HandwritingProfile.student_id == student_id,
        )
    )
    if profile is None:
        profile = await _recompute_student_profile(
            db, school_id=school_id, student_id=student_id, settings=settings
        )
        await db.commit()
        await db.refresh(profile)

    sheets = list(
        (
            await db.scalars(
                select(CaptureSheet)
                .where(
                    CaptureSheet.school_id == school_id,
                    CaptureSheet.student_id == student_id,
                )
                .order_by(CaptureSheet.created_at.desc())
            )
        ).all()
    )
    sample_count = int(
        (
            await db.scalar(
                select(func.count())
                .select_from(CharacterSample)
                .where(
                    CharacterSample.school_id == school_id,
                    CharacterSample.student_id == student_id,
                )
            )
        )
        or 0
    )
    accepted_count = int(
        (
            await db.scalar(
                select(func.count())
                .select_from(CharacterSample)
                .where(
                    CharacterSample.school_id == school_id,
                    CharacterSample.student_id == student_id,
                    CharacterSample.is_accepted.is_(True),
                )
            )
        )
        or 0
    )
    ws_count = int(
        (
            await db.scalar(
                select(func.count())
                .select_from(WritingSample)
                .where(
                    WritingSample.school_id == school_id,
                    WritingSample.student_id == student_id,
                )
            )
        )
        or 0
    )
    ws_verified_count = int(
        (
            await db.scalar(
                select(func.count())
                .select_from(WritingSample)
                .where(
                    WritingSample.school_id == school_id,
                    WritingSample.student_id == student_id,
                    WritingSample.is_verified.is_(True),
                )
            )
        )
        or 0
    )

    return HandwritingProfileResponse(
        student_id=student_id,
        school_id=school_id,
        label_coverage=dict(profile.label_coverage_json or {}),
        common_confusions=list(profile.common_confusions_json or []),
        writing_style_summary=profile.writing_style_summary,
        mean_ocr_cer=profile.mean_ocr_cer,
        character_sample_count=sample_count,
        accepted_character_count=accepted_count,
        writing_sample_count=ws_count,
        verified_writing_sample_count=ws_verified_count,
        capture_sheets=[_to_capture_sheet_response(s) for s in sheets],
        updated_at=profile.updated_at,
    )


async def create_research_export(
    db: AsyncSession,
    storage: StorageBackend,
    *,
    school_id: UUID,
    teacher: Teacher,
    payload: ResearchExportCreateRequest,
    settings: Settings,
    request_id: str,
) -> ResearchExportResponse:
    """Export anonymized writer-grouped handwriting dataset strictly gated by active RESEARCH_EXPORT consent."""
    target_student_ids: list[UUID] = []
    if payload.student_ids:
        seen: set[UUID] = set()
        for sid in payload.student_ids:
            await _verify_student_access(
                db, school_id=school_id, teacher=teacher, student_id=sid
            )
            if sid not in seen:
                seen.add(sid)
                target_student_ids.append(sid)
    else:
        if payload.class_id is not None:
            await verify_class_access(
                db,
                school_id=school_id,
                teacher=teacher,
                class_id=payload.class_id,
                allow_admin=False,
            )
            allowed_class_ids = {payload.class_id}
        else:
            allowed_class_ids = await get_assigned_class_ids(
                db, school_id=school_id, teacher_id=teacher.id
            )
        if not allowed_class_ids:
            raise AppError(403, "CLASS_ACCESS_DENIED", "No assigned classes for export.")

        enrolled_sids = set(
            (
                await db.scalars(
                    select(Enrolment.student_id).where(
                        Enrolment.school_id == school_id,
                        Enrolment.class_id.in_(allowed_class_ids),
                    )
                )
            ).all()
        )
        char_sids = set(
            (
                await db.scalars(
                    select(CharacterSample.student_id).where(
                        CharacterSample.school_id == school_id,
                        CharacterSample.student_id.in_(enrolled_sids),
                    )
                )
            ).all()
        ) if enrolled_sids else set()
        ws_sids = set(
            (
                await db.scalars(
                    select(WritingSample.student_id).where(
                        WritingSample.school_id == school_id,
                        WritingSample.student_id.in_(enrolled_sids),
                    )
                )
            ).all()
        ) if enrolled_sids else set()
        target_student_ids = sorted(char_sids | ws_sids, key=str)

    if not target_student_ids:
        raise AppError(
            422,
            "NO_EXPORTABLE_RECORDS",
            "No students with handwriting samples found for research export.",
        )

    now = datetime.now(timezone.utc)
    consents_by_student: dict[UUID, Consent] = {}
    for sid in target_student_ids:
        candidate_consents = list(
            (
                await db.scalars(
                    select(Consent)
                    .where(
                        Consent.school_id == school_id,
                        Consent.student_id == sid,
                        Consent.purpose == ConsentPurpose.RESEARCH_EXPORT,
                        Consent.withdrawn_at.is_(None),
                    )
                    .order_by(Consent.granted_at.desc())
                )
            ).all()
        )
        active_consent = next(
            (
                c
                for c in candidate_consents
                if c.expires_at is None or _ensure_aware_utc(c.expires_at) > now
            ),
            None,
        )
        if active_consent is None:
            raise AppError(
                403,
                "RESEARCH_CONSENT_REQUIRED",
                f"Active non-withdrawn RESEARCH_EXPORT consent is required for student {sid}.",
            )
        consents_by_student[sid] = active_consent

    # Load PII strings purely to assert none leak into the anonymized bundle
    students = list(
        (
            await db.scalars(
                select(Student).where(
                    Student.school_id == school_id,
                    Student.id.in_(target_student_ids),
                )
            )
        ).all()
    )
    enrol_rolls = list(
        (
            await db.scalars(
                select(Enrolment.roll_number).where(
                    Enrolment.school_id == school_id,
                    Enrolment.student_id.in_(target_student_ids),
                )
            )
        ).all()
    )
    school_obj = await db.scalar(select(School).where(School.id == school_id))
    pii_values: list[str] = []
    for st in students:
        if st.display_name:
            pii_values.append(st.display_name)
        if st.school_record_id:
            pii_values.append(st.school_record_id)
    for roll in enrol_rolls:
        if roll:
            pii_values.append(roll)
    if school_obj and school_obj.name:
        pii_values.append(school_obj.name)

    writer_records: dict[str, list[dict[str, Any]]] = {}
    consent_lineage: list[dict[str, Any]] = []
    total_records = 0

    for sid in sorted(target_student_ids, key=str):
        writer_id = f"writer_{hashlib.sha256(f'{school_id}:{sid}'.encode('utf-8')).hexdigest()[:12]}"
        consent = consents_by_student[sid]
        consent_lineage.append(
            {
                "writer_id": writer_id,
                "consent_id": str(consent.id),
                "purpose": consent.purpose.value,
                "policy_revision": consent.policy_revision,
                "granted_at": _ensure_aware_utc(consent.granted_at).isoformat(),
                "expires_at": (
                    _ensure_aware_utc(consent.expires_at).isoformat()
                    if consent.expires_at
                    else None
                ),
            }
        )

        char_rows = list(
            (
                await db.scalars(
                    select(CharacterSample)
                    .where(
                        CharacterSample.school_id == school_id,
                        CharacterSample.student_id == sid,
                    )
                    .order_by(CharacterSample.char_category.asc(), CharacterSample.char_label.asc(), CharacterSample.sample_index.asc())
                )
            ).all()
        )
        ws_rows = list(
            (
                await db.scalars(
                    select(WritingSample)
                    .where(
                        WritingSample.school_id == school_id,
                        WritingSample.student_id == sid,
                    )
                    .order_by(WritingSample.created_at.asc())
                )
            ).all()
        )

        records_for_writer: list[dict[str, Any]] = []
        for cs in char_rows:
            if not payload.include_unverified and cs.is_accepted is False:
                continue
            if "EMPTY" in list(cs.flags_json or []):
                continue
            records_for_writer.append(
                {
                    "record_type": "character_sample",
                    "writer_id": writer_id,
                    "char_label": cs.char_label,
                    "char_category": cs.char_category,
                    "sample_index": cs.sample_index,
                    "bbox": cs.bbox_json,
                    "quality_score": cs.quality_score,
                    "ink_ratio": cs.ink_ratio,
                    "sharpness": cs.sharpness,
                    "flags": list(cs.flags_json or []),
                    "is_accepted": cs.is_accepted,
                }
            )
        for ws in ws_rows:
            if not payload.include_unverified and not ws.is_verified:
                continue
            records_for_writer.append(
                {
                    "record_type": "writing_sample",
                    "writer_id": writer_id,
                    "verified_text": ws.verified_text,
                    "word_count": ws.word_count,
                    "line_count": ws.line_count,
                    "cer": ws.cer,
                    "confusion_pairs": list(ws.confusion_pairs_json or []),
                    "is_verified": ws.is_verified,
                }
            )
        writer_records[writer_id] = records_for_writer
        total_records += len(records_for_writer)

    # Writer-grouped split assignment (zero writer overlap across train/val/test)
    writers = sorted(writer_records.keys())
    n_writers = len(writers)
    if n_writers == 1:
        train_writers = writers
        val_writers: list[str] = []
        test_writers: list[str] = []
    elif n_writers == 2:
        train_writers = [writers[0]]
        val_writers = []
        test_writers = [writers[1]]
    else:
        n_train = max(1, min(n_writers - 2, int(round(n_writers * payload.train_ratio))))
        rem = n_writers - n_train
        n_val = max(1, rem // 2)
        train_writers = writers[:n_train]
        val_writers = writers[n_train : n_train + n_val]
        test_writers = writers[n_train + n_val :]

    writer_split_map: dict[str, str] = {}
    for w in train_writers:
        writer_split_map[w] = "train"
    for w in val_writers:
        writer_split_map[w] = "val"
    for w in test_writers:
        writer_split_map[w] = "test"

    flat_records: list[dict[str, Any]] = []
    for w in writers:
        split_name = writer_split_map[w]
        for rec in writer_records[w]:
            flat_records.append({**rec, "split": split_name})

    writer_splits = {
        "strategy": "writer_grouped",
        "train": train_writers,
        "val": val_writers,
        "test": test_writers,
        "counts": {
            "train": sum(len(writer_records[w]) for w in train_writers),
            "val": sum(len(writer_records[w]) for w in val_writers),
            "test": sum(len(writer_records[w]) for w in test_writers),
        },
    }

    bundle_obj = {
        "dataset_version": payload.dataset_version,
        "purpose": payload.purpose,
        "generated_at": now.isoformat(),
        "writer_splits": writer_splits,
        "consent_lineage": consent_lineage,
        "records": flat_records,
    }
    assert_no_forbidden_grading_fields(bundle_obj)
    bundle_text = json.dumps(bundle_obj, indent=2, sort_keys=True)
    bundle_lower = bundle_text.lower()

    def _walk_check_pii(obj: Any) -> None:
        forbidden_keys = {
            "display_name",
            "school_record_id",
            "roll_number",
            "student_name",
            "student_id",
            "school_name",
        }
        if isinstance(obj, dict):
            for k, v in obj.items():
                if str(k).strip().lower() in forbidden_keys:
                    raise AppError(
                        500,
                        "PII_LEAK_GUARD_TRIGGERED",
                        f"Forbidden PII key {k!r} found in export bundle.",
                    )
                _walk_check_pii(v)
        elif isinstance(obj, list):
            for item in obj:
                _walk_check_pii(item)
        elif isinstance(obj, str):
            val_norm = obj.strip().lower()
            for pii in pii_values:
                if val_norm == pii.strip().lower():
                    raise AppError(
                        500,
                        "PII_LEAK_GUARD_TRIGGERED",
                        "Export bundle failed anonymized PII-stripping check.",
                    )

    _walk_check_pii(bundle_obj)
    for st in students:
        for pii in (st.display_name, st.school_record_id):
            if pii and len(pii.strip()) >= 4 and pii.strip().lower() in bundle_lower:
                raise AppError(
                    500,
                    "PII_LEAK_GUARD_TRIGGERED",
                    "Export bundle failed anonymized PII-stripping check.",
                )
    if school_obj and school_obj.name and len(school_obj.name.strip()) >= 4:
        if school_obj.name.strip().lower() in bundle_lower:
            raise AppError(
                500,
                "PII_LEAK_GUARD_TRIGGERED",
                "Export bundle failed anonymized PII-stripping check.",
            )

    bundle_bytes = bundle_text.encode("utf-8")
    media_id = uuid4()
    final_key = f"final/{school_id}/{MediaPurpose.EXPORT_BUNDLE.value}/{media_id}.json"
    storage.put_bytes(final_key, bundle_bytes, content_type="application/json")

    export_media = MediaObject(
        id=media_id,
        school_id=school_id,
        owner_teacher_id=teacher.id,
        purpose=MediaPurpose.EXPORT_BUNDLE,
        bucket=storage.bucket_name,
        staging_key=f"staging/{media_id}",
        final_key=final_key,
        claimed_size_bytes=len(bundle_bytes),
        verified_size_bytes=len(bundle_bytes),
        mime_type="application/json",
        verified_sha256=hashlib.sha256(bundle_bytes).hexdigest(),
        lifecycle_state=MediaLifecycleState.READY,
        retention_until=None,
        verified_at=now,
    )
    db.add(export_media)
    await db.flush()

    export_row = ResearchExport(
        school_id=school_id,
        requested_by_teacher_id=teacher.id,
        dataset_version=payload.dataset_version,
        purpose=payload.purpose,
        filter_json={
            "class_id": str(payload.class_id) if payload.class_id else None,
            "include_unverified": payload.include_unverified,
            "writer_count": n_writers,
        },
        export_media_id=export_media.id,
        record_count=total_records,
        writer_splits_json=writer_splits,
        consent_lineage_json=consent_lineage,
    )
    db.add(export_row)
    await db.flush()

    await write_audit_log(
        db,
        school_id=school_id,
        actor_type="TEACHER",
        actor_id=teacher.id,
        action="RESEARCH_EXPORT_CREATED",
        resource_type="research_exports",
        resource_id=export_row.id,
        request_id=request_id,
        metadata={
            "dataset_version": payload.dataset_version,
            "record_count": total_records,
            "writer_count": n_writers,
        },
    )
    await db.commit()
    await db.refresh(export_row)

    download_url = storage.presign_get(
        final_key, expires_in=settings.PRESIGN_TTL_SECONDS
    )
    return ResearchExportResponse(
        id=export_row.id,
        school_id=export_row.school_id,
        requested_by_teacher_id=export_row.requested_by_teacher_id,
        dataset_version=export_row.dataset_version,
        purpose=export_row.purpose,
        export_media_id=export_row.export_media_id,
        record_count=export_row.record_count,
        writer_splits=dict(export_row.writer_splits_json or {}),
        consent_lineage=list(export_row.consent_lineage_json or []),
        download_url=download_url,
        created_at=export_row.created_at,
    )


# ---------------------------------------------------------------------------
# Worker Job Result & Fail Handlers
# ---------------------------------------------------------------------------


async def handle_slice_capture_grid_result(
    session: AsyncSession,
    job: AIJob,
    output: dict[str, Any],
    storage: StorageBackend | None = None,
) -> None:
    """Result handler for SLICE_CAPTURE_GRID: populates 186 CharacterSample rows."""
    parsed = GridSliceResultPayload.model_validate(output)
    sheet = await session.scalar(
        select(CaptureSheet).where(
            CaptureSheet.school_id == job.school_id,
            CaptureSheet.id == parsed.capture_sheet_id,
        )
    )
    if sheet is None:
        raise AppError(404, "CAPTURE_SHEET_NOT_FOUND", "Capture sheet not found.")

    sheet.status = "SLICED"
    prev_align = dict(sheet.alignment_json or {})
    prev_align.update(
        {
            "aligned": parsed.aligned,
            "cell_count": len(parsed.cells),
        }
    )
    sheet.alignment_json = prev_align

    existing_samples = list(
        (
            await session.scalars(
                select(CharacterSample).where(
                    CharacterSample.school_id == job.school_id,
                    CharacterSample.capture_sheet_id == sheet.id,
                )
            )
        ).all()
    )
    existing_map = {
        (s.char_label, s.sample_index): s for s in existing_samples
    }

    for cell in parsed.cells:
        key = (cell.char_label, cell.sample_index)
        existing = existing_map.get(key)
        bbox_dict = cell.norm_bbox.model_dump()
        flags_list = list(cell.flags)
        if existing is not None:
            existing.char_category = cell.char_category
            existing.bbox_json = bbox_dict
            existing.quality_score = cell.quality_score
            existing.ink_ratio = cell.ink_ratio
            existing.sharpness = cell.sharpness
            existing.flags_json = flags_list
        else:
            session.add(
                CharacterSample(
                    school_id=job.school_id,
                    capture_sheet_id=sheet.id,
                    student_id=sheet.student_id,
                    char_label=cell.char_label,
                    char_category=cell.char_category,
                    sample_index=cell.sample_index,
                    crop_media_id=None,
                    bbox_json=bbox_dict,
                    quality_score=cell.quality_score,
                    ink_ratio=cell.ink_ratio,
                    sharpness=cell.sharpness,
                    flags_json=flags_list,
                )
            )

    await session.flush()
    await _recompute_student_profile(
        session, school_id=job.school_id, student_id=sheet.student_id
    )


async def handle_ocr_writing_sample_result(
    session: AsyncSession,
    job: AIJob,
    output: dict[str, Any],
    storage: StorageBackend | None = None,
) -> None:
    """Result handler for OCR_WRITING_SAMPLE: stores raw OCR text on WritingSample."""
    parsed = OcrResultPayload.model_validate(output)
    payload_dict = dict(job.payload_json or {})
    ws_id = _parse_uuid(payload_dict.get("writing_sample_id")) or job.target_entity_id
    ws = await session.scalar(
        select(WritingSample).where(
            WritingSample.school_id == job.school_id,
            WritingSample.id == ws_id,
        )
    )
    if ws is None:
        raise AppError(404, "WRITING_SAMPLE_NOT_FOUND", "Writing sample not found.")
    ws.ocr_text = parsed.raw_text


async def handle_generate_writing_profile_result(
    session: AsyncSession,
    job: AIJob,
    output: dict[str, Any],
    storage: StorageBackend | None = None,
) -> None:
    """Result handler for GENERATE_WRITING_PROFILE: updates writing_style_summary."""
    payload_dict = dict(job.payload_json or {})
    student_id = _parse_uuid(output.get("student_id") or payload_dict.get("student_id"))
    if student_id is None:
        return

    profile = await _recompute_student_profile(
        session, school_id=job.school_id, student_id=student_id
    )
    summary = output.get("writing_style_summary")
    if isinstance(summary, str) and summary.strip():
        profile.writing_style_summary = summary.strip()
        profile.updated_at = datetime.now(timezone.utc)


async def handle_profile_job_fail(
    session: AsyncSession,
    job: AIJob,
    error_code: str,
    error_message: str,
    storage: StorageBackend | None = None,
) -> None:
    if job.kind == TaskKind.SLICE_CAPTURE_GRID:
        payload_dict = dict(job.payload_json or {})
        sheet_id = _parse_uuid(payload_dict.get("capture_sheet_id")) or job.target_entity_id
        sheet = await session.scalar(
            select(CaptureSheet).where(
                CaptureSheet.school_id == job.school_id,
                CaptureSheet.id == sheet_id,
            )
        )
        if sheet is not None:
            sheet.status = "FAILED"


def register_handlers() -> None:
    """Register M7 Handwriting Profile job handlers with job_service."""
    register_job_result_handler(TaskKind.SLICE_CAPTURE_GRID, handle_slice_capture_grid_result)
    register_job_result_handler(TaskKind.OCR_WRITING_SAMPLE, handle_ocr_writing_sample_result)
    register_job_result_handler(
        TaskKind.GENERATE_WRITING_PROFILE, handle_generate_writing_profile_result
    )
    register_job_fail_handler(TaskKind.SLICE_CAPTURE_GRID, handle_profile_job_fail)
