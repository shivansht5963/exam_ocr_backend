"""Immutable result release publishing and formula-safe CSV export service."""

from __future__ import annotations

import csv
import io
from datetime import datetime, timezone
from decimal import Decimal, ROUND_HALF_UP
from typing import Any
from uuid import UUID

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from backend.app.core.concurrency import verify_etag
from backend.app.core.errors import AppError
from backend.app.db.models import (
    Answer,
    Exam,
    ExamQuestion,
    ExamRoster,
    ExamVersion,
    GradeDecision,
    ReleaseItem,
    ResultRelease,
    Student,
    Submission,
    Teacher,
)
from backend.app.schemas.submissions import ReleaseItemResponse, ResultReleaseResponse
from backend.app.services.audit_service import write_audit_log
from backend.app.services.submission_service import get_exam_with_access
from shared.schemas import AttendanceStatus, ExamState, SubmissionState, format_mark


def sanitize_csv_cell(value: Any) -> str:
    """Neutralize spreadsheet formula injection (=, +, -, @, leading tab/CR)."""
    if value is None:
        return ""
    text = str(value)
    if text.startswith(("\t", "\r")) or text.lstrip(" \t\r").startswith(("=", "+", "-", "@")):
        return "'" + text
    return text


def _to_release_item_response(item: ReleaseItem) -> ReleaseItemResponse:
    return ReleaseItemResponse(
        id=item.id,
        school_id=item.school_id,
        result_release_id=item.result_release_id,
        exam_roster_id=item.exam_roster_id,
        submission_id=item.submission_id,
        roll_number=item.roll_number,
        attendance_status=item.attendance_status,
        per_question_marks=dict(item.per_question_marks_json or {}),
        total_marks=item.total_marks,
        max_marks=item.max_marks,
        decision_ids=list(item.decision_ids_json or []),
        created_at=item.created_at,
    )


def _to_release_response(
    release: ResultRelease,
    items: list[ReleaseItem],
) -> ResultReleaseResponse:
    return ResultReleaseResponse(
        id=release.id,
        school_id=release.school_id,
        exam_id=release.exam_id,
        exam_version_id=release.exam_version_id,
        release_revision=release.release_revision,
        superseded_release_id=release.superseded_release_id,
        released_by_teacher_id=release.released_by_teacher_id,
        reopen_reason=release.reopen_reason,
        released_at=release.released_at,
        items=[_to_release_item_response(i) for i in items],
    )


async def publish_exam_results(
    db: AsyncSession,
    *,
    school_id: UUID,
    teacher: Teacher,
    exam_id: UUID,
    expected_etag: int | str | None,
    if_match_header: str | None,
    request_id: str,
    commit: bool = True,
) -> tuple[int, ResultReleaseResponse]:
    exam = await get_exam_with_access(
        db, school_id=school_id, teacher=teacher, exam_id=exam_id
    )
    verify_etag(exam.etag, if_match_header, expected_etag)

    if exam.state not in (ExamState.PUBLISHED, ExamState.MARKING):
        raise AppError(
            409,
            "INVALID_EXAM_STATE",
            f"Cannot publish results when exam is in state {exam.state.value}.",
        )
    if exam.current_version_id is None:
        raise AppError(409, "EXAM_VERSION_MISSING", "Published exam version not found.")

    exam_ver = await db.scalar(
        select(ExamVersion).where(
            ExamVersion.school_id == school_id,
            ExamVersion.id == exam.current_version_id,
        )
    )
    if exam_ver is None:
        raise AppError(409, "EXAM_VERSION_MISSING", "Published exam version not found.")

    roster_rows = list(
        (
            await db.scalars(
                select(ExamRoster)
                .where(
                    ExamRoster.school_id == school_id,
                    ExamRoster.exam_version_id == exam_ver.id,
                )
                .order_by(ExamRoster.roll_number.asc())
            )
        ).all()
    )
    exam_questions = list(
        (
            await db.scalars(
                select(ExamQuestion)
                .where(
                    ExamQuestion.school_id == school_id,
                    ExamQuestion.exam_version_id == exam_ver.id,
                )
                .order_by(ExamQuestion.display_order.asc())
            )
        ).all()
    )
    eq_by_id = {eq.id: eq for eq in exam_questions}

    all_subs = list(
        (
            await db.scalars(
                select(Submission).where(
                    Submission.school_id == school_id,
                    Submission.exam_version_id == exam_ver.id,
                )
            )
        ).all()
    )
    # Select the latest revision per (exam_roster_id, attempt_number)
    latest_by_roster_attempt: dict[tuple[UUID, int], Submission] = {}
    for sub in all_subs:
        key = (sub.exam_roster_id, sub.attempt_number)
        prev = latest_by_roster_attempt.get(key)
        if prev is None or sub.revision > prev.revision:
            latest_by_roster_attempt[key] = sub

    latest_sub_by_roster: dict[UUID, Submission] = {}
    for (rid, attempt_num), sub in latest_by_roster_attempt.items():
        prev = latest_sub_by_roster.get(rid)
        if prev is None or attempt_num > prev.attempt_number:
            latest_sub_by_roster[rid] = sub

    missing_rolls: list[str] = []
    for roster in roster_rows:
        if roster.attendance_status != AttendanceStatus.PRESENT:
            continue
        sub = latest_sub_by_roster.get(roster.id)
        if sub is None or sub.state != SubmissionState.APPROVED:
            missing_rolls.append(roster.roll_number)

    if missing_rolls:
        raise AppError(
            409,
            "INCOMPLETE_SUBMISSIONS",
            f"Cannot publish results; missing or unapproved submissions for rolls: {missing_rolls}",
            details={"missing_rolls": missing_rolls},
        )

    prev_release = await db.scalar(
        select(ResultRelease)
        .where(
            ResultRelease.school_id == school_id,
            ResultRelease.exam_id == exam.id,
        )
        .order_by(ResultRelease.release_revision.desc())
        .limit(1)
    )
    release_revision = (prev_release.release_revision + 1) if prev_release else 1
    superseded_id = prev_release.id if prev_release else None

    reopen_reasons = [
        s.reopen_reason
        for s in latest_sub_by_roster.values()
        if s.reopen_reason and s.revision > 1
    ]
    release_reopen_reason = "; ".join(reopen_reasons) if reopen_reasons else None

    now = datetime.now(timezone.utc)
    release = ResultRelease(
        school_id=school_id,
        exam_id=exam.id,
        exam_version_id=exam_ver.id,
        release_revision=release_revision,
        superseded_release_id=superseded_id,
        released_by_teacher_id=teacher.id,
        reopen_reason=release_reopen_reason,
        released_at=now,
    )
    db.add(release)
    await db.flush()

    max_marks = Decimal(str(exam_ver.total_marks)).quantize(
        Decimal("0.01"), rounding=ROUND_HALF_UP
    )
    created_items: list[ReleaseItem] = []

    for roster in roster_rows:
        if roster.attendance_status != AttendanceStatus.PRESENT:
            item = ReleaseItem(
                school_id=school_id,
                result_release_id=release.id,
                exam_roster_id=roster.id,
                submission_id=None,
                roll_number=roster.roll_number,
                attendance_status=roster.attendance_status,
                per_question_marks_json={},
                total_marks=None,
                max_marks=max_marks,
                decision_ids_json=[],
            )
            db.add(item)
            created_items.append(item)
            continue

        sub = latest_sub_by_roster[roster.id]
        answers = list(
            (
                await db.scalars(
                    select(Answer).where(
                        Answer.school_id == school_id,
                        Answer.submission_id == sub.id,
                    )
                )
            ).all()
        )
        ans_ids = [a.id for a in answers]
        decs_by_ans: dict[UUID, GradeDecision] = {}
        if ans_ids:
            decs = (
                await db.scalars(
                    select(GradeDecision).where(
                        GradeDecision.school_id == school_id,
                        GradeDecision.answer_id.in_(ans_ids),
                        GradeDecision.is_current.is_(True),
                    )
                )
            ).all()
            decs_by_ans = {d.answer_id: d for d in decs}

        per_q_marks: dict[str, Any] = {}
        decision_ids: list[str] = []
        for ans in answers:
            eq = eq_by_id.get(ans.exam_question_id)
            dec = decs_by_ans.get(ans.id)
            if eq is None or dec is None:
                continue
            if dec.is_counted:
                per_q_marks[eq.label] = format_mark(Decimal(str(dec.total_marks)))
                decision_ids.append(str(dec.id))
            else:
                per_q_marks[eq.label] = None

        item = ReleaseItem(
            school_id=school_id,
            result_release_id=release.id,
            exam_roster_id=roster.id,
            submission_id=sub.id,
            roll_number=roster.roll_number,
            attendance_status=roster.attendance_status,
            per_question_marks_json=per_q_marks,
            total_marks=sub.total_awarded_marks,
            max_marks=max_marks,
            decision_ids_json=decision_ids,
        )
        db.add(item)
        created_items.append(item)

    await db.flush()

    exam.latest_release_id = release.id
    exam.state = ExamState.CLOSED
    exam.etag += 1
    exam.updated_at = now

    await write_audit_log(
        db,
        school_id=school_id,
        actor_type="TEACHER",
        actor_id=teacher.id,
        action="RESULTS_PUBLISH",
        resource_type="result_releases",
        resource_id=release.id,
        revision=release.release_revision,
        reason=release_reopen_reason,
        request_id=request_id,
        metadata={
            "exam_id": str(exam.id),
            "item_count": len(created_items),
            "superseded_release_id": str(superseded_id) if superseded_id else None,
        },
    )
    if commit:
        await db.commit()
        await db.refresh(release)
        for it in created_items:
            await db.refresh(it)
    return exam.etag, _to_release_response(release, created_items)


async def get_release_detail(
    db: AsyncSession,
    *,
    school_id: UUID,
    teacher: Teacher,
    exam_id: UUID,
    release_revision: int | None = None,
) -> tuple[int, ResultReleaseResponse]:
    exam = await get_exam_with_access(
        db, school_id=school_id, teacher=teacher, exam_id=exam_id
    )
    release = await _resolve_release(
        db, school_id=school_id, exam=exam, release_revision=release_revision
    )
    items = list(
        (
            await db.scalars(
                select(ReleaseItem)
                .where(
                    ReleaseItem.school_id == school_id,
                    ReleaseItem.result_release_id == release.id,
                )
                .order_by(ReleaseItem.roll_number.asc())
            )
        ).all()
    )
    return exam.etag, _to_release_response(release, items)


async def _resolve_release(
    db: AsyncSession,
    *,
    school_id: UUID,
    exam: Exam,
    release_revision: int | None,
) -> ResultRelease:
    release: ResultRelease | None = None
    if release_revision is not None:
        release = await db.scalar(
            select(ResultRelease).where(
                ResultRelease.school_id == school_id,
                ResultRelease.exam_id == exam.id,
                ResultRelease.release_revision == release_revision,
            )
        )
    elif exam.latest_release_id is not None:
        release = await db.scalar(
            select(ResultRelease).where(
                ResultRelease.school_id == school_id,
                ResultRelease.id == exam.latest_release_id,
            )
        )
    else:
        release = await db.scalar(
            select(ResultRelease)
            .where(
                ResultRelease.school_id == school_id,
                ResultRelease.exam_id == exam.id,
            )
            .order_by(ResultRelease.release_revision.desc())
            .limit(1)
        )

    if release is None:
        raise AppError(
            404,
            "RESULTS_NOT_PUBLISHED",
            "No published result release found for this exam.",
        )
    return release


async def export_results_csv(
    db: AsyncSession,
    *,
    school_id: UUID,
    teacher: Teacher,
    exam_id: UUID,
    release_revision: int | None = None,
) -> tuple[str, str, int]:
    exam = await get_exam_with_access(
        db, school_id=school_id, teacher=teacher, exam_id=exam_id
    )
    release = await _resolve_release(
        db, school_id=school_id, exam=exam, release_revision=release_revision
    )

    eqs = list(
        (
            await db.scalars(
                select(ExamQuestion)
                .where(
                    ExamQuestion.school_id == school_id,
                    ExamQuestion.exam_version_id == release.exam_version_id,
                )
                .order_by(ExamQuestion.display_order.asc())
            )
        ).all()
    )
    q_labels = [eq.label for eq in eqs]

    rows = (
        await db.execute(
            select(ReleaseItem, Student)
            .join(
                ExamRoster,
                (ExamRoster.school_id == ReleaseItem.school_id)
                & (ExamRoster.id == ReleaseItem.exam_roster_id),
            )
            .join(
                Student,
                (Student.school_id == ExamRoster.school_id)
                & (Student.id == ExamRoster.student_id),
            )
            .where(
                ReleaseItem.school_id == school_id,
                ReleaseItem.result_release_id == release.id,
            )
            .order_by(ReleaseItem.roll_number.asc())
        )
    ).all()

    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    header = [
        "roll_number",
        "student_alias",
        "attendance_status",
        *q_labels,
        "total_marks",
        "max_marks",
        "release_revision",
    ]
    writer.writerow([sanitize_csv_cell(col) for col in header])

    for item, student in rows:
        per_q = item.per_question_marks_json or {}
        q_cells = [
            sanitize_csv_cell(per_q.get(lbl)) if per_q.get(lbl) is not None else ""
            for lbl in q_labels
        ]
        total_cell = (
            format_mark(Decimal(str(item.total_marks)))
            if item.total_marks is not None
            else ""
        )
        max_cell = format_mark(Decimal(str(item.max_marks)))
        row_cells = [
            sanitize_csv_cell(item.roll_number),
            sanitize_csv_cell(student.display_name),
            sanitize_csv_cell(item.attendance_status.value),
            *q_cells,
            sanitize_csv_cell(total_cell),
            sanitize_csv_cell(max_cell),
            sanitize_csv_cell(release.release_revision),
        ]
        writer.writerow(row_cells)

    filename = f"exam_{exam.id}_release_r{release.release_revision}.csv"
    return buf.getvalue(), filename, exam.etag
