"""Submission lifecycle, page attachment, MAP_SUBMISSION_PAGES/OCR_HANDWRITING handlers, spans, text edits, and manual takeover."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any
from uuid import UUID

from sqlalchemy import and_, delete, exists, func, or_, select, update
from sqlalchemy.ext.asyncio import AsyncSession

from backend.app.config import Settings, get_settings
from backend.app.core.concurrency import verify_etag
from backend.app.core.errors import AppError
from backend.app.db.models import (
    AIJob,
    Answer,
    AnswerRevision,
    AnswerSpan,
    Exam,
    ExamQuestion,
    ExamRoster,
    ExamVersion,
    GradeDecision,
    GradeDraft,
    MediaObject,
    OcrRun,
    SchoolClass,
    Student,
    Subject,
    Submission,
    SubmissionPage,
    Teacher,
    TeacherClass,
)
from backend.app.schemas.common import CursorPage, decode_cursor, encode_cursor
from backend.app.schemas.jobs import AIStatusResponse
from backend.app.schemas.submissions import (
    AnswerDetailResponse,
    AnswerRevisionResponse,
    AnswerSpanResponse,
    AnswerSpansPatchRequest,
    AnswerTextPatchRequest,
    GradeDecisionResponse,
    GradeDraftResponse,
    InboxResponse,
    InboxSubmissionItem,
    ManualTakeoverResponse,
    SubmissionCreateRequest,
    SubmissionDetailResponse,
    SubmissionPageResponse,
    SubmissionPagesAttachRequest,
    SubmissionProcessResponse,
    SubmissionResponse,
)
from backend.app.services.audit_service import write_audit_log
from backend.app.services.auth_service import verify_class_access
from backend.app.services.job_service import (
    cancel_active_jobs_for_entity,
    enqueue_job,
    get_ai_status,
    register_job_fail_handler,
    register_job_result_handler,
)
from backend.app.services.storage_service import StorageBackend
from shared.schemas import (
    AttendanceStatus,
    CaptureMode,
    CriterionScoreItem,
    ExamState,
    JobStatus,
    MapPagesResultPayload,
    MappingStatus,
    MediaLifecycleState,
    NormBBox,
    OcrResultPayload,
    SubmissionState,
    TargetQueue,
    TaskKind,
    UserRole,
)

_HANDLERS_REGISTERED = False


def _to_submission_response(
    sub: Submission, *, summary: dict[str, Any] | None = None
) -> SubmissionResponse:
    return SubmissionResponse(
        id=sub.id,
        school_id=sub.school_id,
        exam_id=sub.exam_id,
        exam_version_id=sub.exam_version_id,
        exam_roster_id=sub.exam_roster_id,
        attempt_number=sub.attempt_number,
        revision=sub.revision,
        state=sub.state,
        capture_mode=sub.capture_mode,
        uploaded_by_teacher_id=sub.uploaded_by_teacher_id,
        total_awarded_marks=sub.total_awarded_marks,
        approved_by_teacher_id=sub.approved_by_teacher_id,
        approved_at=sub.approved_at,
        reopen_reason=sub.reopen_reason,
        reopened_by_teacher_id=sub.reopened_by_teacher_id,
        etag=sub.etag,
        created_at=sub.created_at,
        updated_at=sub.updated_at,
        roll_number=summary.get("roll_number") if summary else None,
        student_display_name=summary.get("student_display_name") if summary else None,
        page_count=summary.get("page_count") if summary else None,
        mapped_answer_count=summary.get("mapped_answer_count") if summary else None,
        unresolved_answer_count=summary.get("unresolved_answer_count") if summary else None,
        total_answer_count=summary.get("total_answer_count") if summary else None,
    )


async def _load_submission_summary_map(
    db: AsyncSession,
    *,
    school_id: UUID,
    subs: list[Submission],
) -> dict[UUID, dict[str, Any]]:
    if not subs:
        return {}
    sub_ids = [s.id for s in subs]
    roster_ids = list({s.exam_roster_id for s in subs})

    roster_rows = (
        await db.execute(
            select(ExamRoster.id, ExamRoster.roll_number, Student.display_name)
            .outerjoin(
                Student,
                (Student.school_id == ExamRoster.school_id)
                & (Student.id == ExamRoster.student_id),
            )
            .where(
                ExamRoster.school_id == school_id,
                ExamRoster.id.in_(roster_ids),
            )
        )
    ).all()
    roster_info = {rid: (roll, name) for rid, roll, name in roster_rows}

    page_rows = (
        await db.execute(
            select(SubmissionPage.submission_id, func.count(SubmissionPage.id))
            .where(
                SubmissionPage.school_id == school_id,
                SubmissionPage.submission_id.in_(sub_ids),
                SubmissionPage.is_active.is_(True),
            )
            .group_by(SubmissionPage.submission_id)
        )
    ).all()
    page_counts = {sid: int(cnt) for sid, cnt in page_rows}

    answer_rows = (
        await db.execute(
            select(Answer.submission_id, Answer.mapping_status).where(
                Answer.school_id == school_id,
                Answer.submission_id.in_(sub_ids),
            )
        )
    ).all()
    mapped_counts: dict[UUID, int] = {sid: 0 for sid in sub_ids}
    unresolved_counts: dict[UUID, int] = {sid: 0 for sid in sub_ids}
    total_counts: dict[UUID, int] = {sid: 0 for sid in sub_ids}
    for sid, m_status in answer_rows:
        total_counts[sid] = total_counts.get(sid, 0) + 1
        if m_status in (MappingStatus.MAPPED, MappingStatus.CONFIRMED_BLANK):
            mapped_counts[sid] = mapped_counts.get(sid, 0) + 1
        elif m_status in (MappingStatus.AMBIGUOUS, MappingStatus.POTENTIALLY_BLANK):
            unresolved_counts[sid] = unresolved_counts.get(sid, 0) + 1

    out: dict[UUID, dict[str, Any]] = {}
    for s in subs:
        roll, name = roster_info.get(s.exam_roster_id, ("", ""))
        out[s.id] = {
            "roll_number": roll or "",
            "student_display_name": name or "",
            "page_count": page_counts.get(s.id, 0),
            "mapped_answer_count": mapped_counts.get(s.id, 0),
            "unresolved_answer_count": unresolved_counts.get(s.id, 0),
            "total_answer_count": total_counts.get(s.id, 0),
        }
    return out


def _to_span_response(sp: AnswerSpan) -> AnswerSpanResponse:
    return AnswerSpanResponse(
        id=sp.id,
        school_id=sp.school_id,
        answer_id=sp.answer_id,
        submission_id=sp.submission_id,
        page_id=sp.page_id,
        page_revision=sp.page_revision,
        span_order=sp.span_order,
        norm_bbox=NormBBox.model_validate(sp.norm_bbox_json),
        source=sp.source,
        is_confirmed=sp.is_confirmed,
        created_at=sp.created_at,
    )


async def visual_reviews(db: AsyncSession, school_id: UUID, answer_ids: list[UUID]) -> dict[UUID, list[str]]:
    """Most recent linked scan per answer. Teacher text edits cannot erase diagram evidence."""
    if not answer_ids:
        return {}
    rows = await db.execute(
        select(AnswerRevision.answer_id, OcrRun.warnings_json)
        .join(OcrRun, OcrRun.id == AnswerRevision.linked_ocr_run_id)
        .where(AnswerRevision.school_id == school_id, OcrRun.school_id == school_id,
               AnswerRevision.answer_id.in_(answer_ids), OcrRun.answer_id == AnswerRevision.answer_id)
        .order_by(AnswerRevision.revision_num.desc())
    )
    result = {}
    for aid, warnings in rows:
        if aid not in result:
            result[aid] = [w for w in (warnings or []) if isinstance(w, str) and w.startswith("review:")]
    return result


def _to_revision_response(rev: AnswerRevision) -> AnswerRevisionResponse:
    return AnswerRevisionResponse(
        id=rev.id,
        school_id=rev.school_id,
        answer_id=rev.answer_id,
        revision_num=rev.revision_num,
        linked_ocr_run_id=rev.linked_ocr_run_id,
        transcript_text=rev.transcript_text,
        editor_teacher_id=rev.editor_teacher_id,
        edit_reason=rev.edit_reason,
        created_at=rev.created_at,
    )


def to_grade_draft_response(draft: GradeDraft) -> GradeDraftResponse:
    return GradeDraftResponse(
        id=draft.id,
        school_id=draft.school_id,
        answer_id=draft.answer_id,
        answer_revision_id=draft.answer_revision_id,
        answer_key_id=draft.answer_key_id,
        model_id=draft.model_id,
        prompt_version=draft.prompt_version,
        criteria=[CriterionScoreItem.model_validate(c) for c in (draft.criteria_json or [])],
        raw_total=draft.raw_total,
        ai_confidence=draft.ai_confidence,
        warnings=[str(w) for w in (draft.warnings_json or [])],
        validation_status=draft.validation_status,
        rejection_reasons=[str(r) for r in (draft.rejection_reasons_json or [])],
        is_stale=draft.is_stale,
        created_at=draft.created_at,
    )


def to_grade_decision_response(dec: GradeDecision) -> GradeDecisionResponse:
    return GradeDecisionResponse(
        id=dec.id,
        school_id=dec.school_id,
        answer_id=dec.answer_id,
        answer_revision_id=dec.answer_revision_id,
        optional_draft_id=dec.optional_draft_id,
        is_counted=dec.is_counted,
        criterion_marks=[
            CriterionScoreItem.model_validate(c) for c in (dec.criterion_marks_json or [])
        ],
        total_marks=dec.total_marks,
        override_reason=dec.override_reason,
        reviewer_teacher_id=dec.reviewer_teacher_id,
        decided_at=dec.decided_at,
        is_current=dec.is_current,
        created_at=dec.created_at,
    )


async def get_exam_with_access(
    db: AsyncSession,
    *,
    school_id: UUID,
    teacher: Teacher,
    exam_id: UUID,
) -> Exam:
    exam = await db.scalar(
        select(Exam).where(Exam.school_id == school_id, Exam.id == exam_id)
    )
    if exam is None:
        raise AppError(404, "EXAM_NOT_FOUND", "Exam not found.")
    await verify_class_access(
        db,
        school_id=school_id,
        teacher=teacher,
        class_id=exam.class_id,
        subject_id=exam.subject_id,
        allow_admin=False,
    )
    return exam


async def get_submission_with_access(
    db: AsyncSession,
    *,
    school_id: UUID,
    teacher: Teacher,
    submission_id: UUID,
) -> tuple[Submission, Exam]:
    sub = await db.scalar(
        select(Submission).where(
            Submission.school_id == school_id,
            Submission.id == submission_id,
        )
    )
    if sub is None:
        raise AppError(404, "SUBMISSION_NOT_FOUND", "Submission not found.")
    exam = await get_exam_with_access(
        db, school_id=school_id, teacher=teacher, exam_id=sub.exam_id
    )
    return sub, exam


async def get_answer_with_access(
    db: AsyncSession,
    *,
    school_id: UUID,
    teacher: Teacher,
    answer_id: UUID,
) -> tuple[Answer, Submission, Exam]:
    ans = await db.scalar(
        select(Answer).where(Answer.school_id == school_id, Answer.id == answer_id)
    )
    if ans is None:
        raise AppError(404, "ANSWER_NOT_FOUND", "Answer not found.")
    sub, exam = await get_submission_with_access(
        db, school_id=school_id, teacher=teacher, submission_id=ans.submission_id
    )
    return ans, sub, exam


async def create_submission(
    db: AsyncSession,
    *,
    school_id: UUID,
    teacher: Teacher,
    exam_id: UUID,
    payload: SubmissionCreateRequest,
    request_id: str,
    commit: bool = True,
) -> SubmissionResponse:
    exam = await get_exam_with_access(
        db, school_id=school_id, teacher=teacher, exam_id=exam_id
    )
    if exam.state == ExamState.DRAFT or exam.current_version_id is None:
        raise AppError(
            409,
            "EXAM_NOT_PUBLISHED",
            "Exam must be published before creating submissions.",
        )
    if exam.state == ExamState.CLOSED:
        raise AppError(
            409,
            "EXAM_CLOSED",
            "Exam is CLOSED; reopen a submission before uploading.",
        )

    roster = await db.scalar(
        select(ExamRoster).where(
            ExamRoster.school_id == school_id,
            ExamRoster.id == payload.exam_roster_id,
            ExamRoster.exam_version_id == exam.current_version_id,
        )
    )
    if roster is None:
        raise AppError(
            422,
            "INVALID_EXAM_ROSTER",
            "exam_roster_id does not belong to the current published exam version.",
        )
    if roster.attendance_status != AttendanceStatus.PRESENT:
        raise AppError(
            409,
            "ROSTER_NOT_PRESENT",
            f"Student attendance status is {roster.attendance_status.value}.",
        )

    existing = await db.scalar(
        select(Submission).where(
            Submission.school_id == school_id,
            Submission.exam_version_id == exam.current_version_id,
            Submission.exam_roster_id == roster.id,
            Submission.attempt_number == payload.attempt_number,
        )
    )
    if existing is not None:
        raise AppError(
            409,
            "SUBMISSION_ALREADY_EXISTS",
            "A submission already exists for this roster entry and attempt.",
        )

    now = datetime.now(timezone.utc)
    sub = Submission(
        school_id=school_id,
        exam_id=exam.id,
        exam_version_id=exam.current_version_id,
        exam_roster_id=roster.id,
        attempt_number=payload.attempt_number,
        revision=1,
        state=SubmissionState.UPLOADED,
        capture_mode=payload.capture_mode or exam.capture_mode,
        uploaded_by_teacher_id=teacher.id,
        etag=1,
    )
    db.add(sub)
    await db.flush()

    if exam.state == ExamState.PUBLISHED:
        exam.state = ExamState.MARKING
        exam.etag += 1
        exam.updated_at = now

    await write_audit_log(
        db,
        school_id=school_id,
        actor_type="TEACHER",
        actor_id=teacher.id,
        action="SUBMISSION_CREATE",
        resource_type="submissions",
        resource_id=sub.id,
        revision=sub.revision,
        request_id=request_id,
        metadata={
            "exam_id": str(exam.id),
            "exam_roster_id": str(roster.id),
            "attempt_number": sub.attempt_number,
            "capture_mode": sub.capture_mode.value,
        },
    )
    if commit:
        await db.commit()
        await db.refresh(sub)
    return _to_submission_response(sub)


async def list_submissions(
    db: AsyncSession,
    *,
    school_id: UUID,
    teacher: Teacher,
    exam_id: UUID,
    state: SubmissionState | None = None,
    cursor: str | None = None,
    limit: int = 50,
) -> CursorPage[SubmissionResponse]:
    await get_exam_with_access(db, school_id=school_id, teacher=teacher, exam_id=exam_id)

    stmt = select(Submission).where(
        Submission.school_id == school_id,
        Submission.exam_id == exam_id,
    )
    if state is not None:
        stmt = stmt.where(Submission.state == state)

    if cursor:
        ts, sid = decode_cursor(cursor)
        stmt = stmt.where(
            or_(
                Submission.created_at > ts,
                and_(Submission.created_at == ts, Submission.id > sid),
            )
        )
    stmt = stmt.order_by(Submission.created_at.asc(), Submission.id.asc()).limit(limit + 1)
    rows = list((await db.scalars(stmt)).all())
    has_more = len(rows) > limit
    page = rows[:limit]
    next_cursor = encode_cursor(page[-1].created_at, page[-1].id) if has_more and page else None
    summary_map = await _load_submission_summary_map(db, school_id=school_id, subs=page)
    return CursorPage(
        items=[_to_submission_response(s, summary=summary_map.get(s.id)) for s in page],
        next_cursor=next_cursor,
    )


async def list_inbox(
    db: AsyncSession,
    *,
    school_id: UUID,
    teacher: Teacher,
    exam_id: UUID | None = None,
    state: SubmissionState | None = None,
    cursor: str | None = None,
    limit: int = 50,
    settings: Settings | None = None,
) -> InboxResponse:
    assigned_exists = exists(
        select(TeacherClass.id).where(
            TeacherClass.school_id == Exam.school_id,
            TeacherClass.teacher_id == teacher.id,
            TeacherClass.class_id == Exam.class_id,
            TeacherClass.subject_id == Exam.subject_id,
        )
    )
    stmt = (
        select(Submission, Exam)
        .join(
            Exam,
            (Exam.school_id == Submission.school_id) & (Exam.id == Submission.exam_id),
        )
        .where(
            Submission.school_id == school_id,
            assigned_exists,
        )
    )
    if exam_id is not None:
        stmt = stmt.where(Submission.exam_id == exam_id)
    if state is not None:
        stmt = stmt.where(Submission.state == state)

    if cursor:
        ts, sid = decode_cursor(cursor)
        stmt = stmt.where(
            or_(
                Submission.updated_at < ts,
                and_(Submission.updated_at == ts, Submission.id < sid),
            )
        )
    stmt = stmt.order_by(Submission.updated_at.desc(), Submission.id.desc()).limit(limit + 1)
    rows = (await db.execute(stmt)).all()
    has_more = len(rows) > limit
    page_rows = rows[:limit]
    next_cursor = (
        encode_cursor(page_rows[-1][0].updated_at, page_rows[-1][0].id)
        if has_more and page_rows
        else None
    )

    subs = [sub for sub, _ in page_rows]
    exams = [ex for _, ex in page_rows]
    summary_map = await _load_submission_summary_map(db, school_id=school_id, subs=subs)

    class_ids = list({ex.class_id for ex in exams})
    subject_ids = list({ex.subject_id for ex in exams})
    class_name_by_id: dict[UUID, str] = {}
    if class_ids:
        c_rows = (
            await db.execute(
                select(SchoolClass.id, SchoolClass.name).where(
                    SchoolClass.school_id == school_id,
                    SchoolClass.id.in_(class_ids),
                )
            )
        ).all()
        class_name_by_id = {cid: cname for cid, cname in c_rows}

    subject_code_by_id: dict[UUID, str] = {}
    if subject_ids:
        s_rows = (
            await db.execute(
                select(Subject.id, Subject.code).where(
                    Subject.school_id == school_id,
                    Subject.id.in_(subject_ids),
                )
            )
        ).all()
        subject_code_by_id = {sid: scode for sid, scode in s_rows}

    items: list[InboxSubmissionItem] = []
    for sub, ex in page_rows:
        sm = summary_map.get(sub.id, {})
        items.append(
            InboxSubmissionItem(
                id=sub.id,
                submission_id=sub.id,
                exam_id=sub.exam_id,
                exam_title=ex.title,
                subject_code=subject_code_by_id.get(ex.subject_id, ""),
                class_name=class_name_by_id.get(ex.class_id, ""),
                exam_roster_id=sub.exam_roster_id,
                roll_number=sm.get("roll_number", ""),
                student_display_name=sm.get("student_display_name", ""),
                attempt_number=sub.attempt_number,
                revision=sub.revision,
                state=sub.state,
                page_count=int(sm.get("page_count", 0)),
                mapped_answer_count=int(sm.get("mapped_answer_count", 0)),
                unresolved_answer_count=int(sm.get("unresolved_answer_count", 0)),
                total_answer_count=int(sm.get("total_answer_count", 0)),
                total_awarded_marks=sub.total_awarded_marks,
                etag=sub.etag,
                updated_at=sub.updated_at,
            )
        )

    ai_status_dict = await get_ai_status(
        db,
        school_id=school_id,
        settings=settings or get_settings(),
    )
    ai_status_dict["ocr_provider"] = (settings or get_settings()).OCR_PROVIDER
    return InboxResponse(
        items=items,
        next_cursor=next_cursor,
        ai_status=AIStatusResponse(**ai_status_dict),
    )


async def attach_submission_pages(
    db: AsyncSession,
    storage: StorageBackend,
    *,
    school_id: UUID,
    teacher: Teacher,
    submission_id: UUID,
    payload: SubmissionPagesAttachRequest,
    settings: Settings | None = None,
    request_id: str,
) -> list[SubmissionPageResponse]:
    sub, _ = await get_submission_with_access(
        db, school_id=school_id, teacher=teacher, submission_id=submission_id
    )
    if sub.state in (SubmissionState.PROCESSING, SubmissionState.APPROVED):
        raise AppError(
            409,
            "INVALID_SUBMISSION_STATE",
            f"Cannot modify pages while submission is in state {sub.state.value}.",
        )

    if len(set(payload.media_ids)) != len(payload.media_ids):
        raise AppError(422, "DUPLICATE_MEDIA_IDS", "Duplicate media_id in pages list.")

    media_rows = list(
        (
            await db.scalars(
                select(MediaObject).where(
                    MediaObject.school_id == school_id,
                    MediaObject.id.in_(payload.media_ids),
                )
            )
        ).all()
    )
    media_by_id = {m.id: m for m in media_rows}

    for mid in payload.media_ids:
        media = media_by_id.get(mid)
        if media is None:
            raise AppError(404, "MEDIA_NOT_FOUND", f"Media {mid} not found.")
        if media.owner_teacher_id != teacher.id and teacher.role != UserRole.SCHOOL_ADMIN:
            raise AppError(403, "MEDIA_ACCESS_DENIED", f"Access denied to media {mid}.")
        if media.lifecycle_state != MediaLifecycleState.READY:
            raise AppError(
                409,
                "MEDIA_NOT_READY",
                f"Media {mid} is in state {media.lifecycle_state.value}; must be READY.",
            )

    existing_max_rev = await db.scalar(
        select(func.max(SubmissionPage.page_revision)).where(
            SubmissionPage.school_id == school_id,
            SubmissionPage.submission_id == sub.id,
        )
    )
    next_page_rev = int(existing_max_rev or 0) + 1

    await db.execute(
        update(SubmissionPage)
        .where(
            SubmissionPage.school_id == school_id,
            SubmissionPage.submission_id == sub.id,
            SubmissionPage.is_active.is_(True),
        )
        .values(is_active=False)
    )
    await db.flush()

    new_pages: list[SubmissionPage] = []
    for page_num, mid in enumerate(payload.media_ids, start=1):
        page = SubmissionPage(
            school_id=school_id,
            submission_id=sub.id,
            page_number=page_num,
            page_revision=next_page_rev,
            raw_media_id=mid,
            is_active=True,
        )
        db.add(page)
        new_pages.append(page)

    sub.etag += 1
    sub.updated_at = datetime.now(timezone.utc)
    await db.flush()

    await write_audit_log(
        db,
        school_id=school_id,
        actor_type="TEACHER",
        actor_id=teacher.id,
        action="SUBMISSION_PAGES_ATTACH",
        resource_type="submissions",
        resource_id=sub.id,
        revision=sub.revision,
        request_id=request_id,
        metadata={"page_count": len(new_pages), "page_revision": next_page_rev},
    )
    await db.commit()

    cfg = settings or get_settings()
    ttl = cfg.PRESIGN_TTL_SECONDS
    responses: list[SubmissionPageResponse] = []
    for p in new_pages:
        await db.refresh(p)
        m = media_by_id[p.raw_media_id]
        responses.append(
            SubmissionPageResponse(
                id=p.id,
                school_id=p.school_id,
                submission_id=p.submission_id,
                page_number=p.page_number,
                page_revision=p.page_revision,
                raw_media_id=p.raw_media_id,
                clean_media_id=p.clean_media_id,
                access_url=(
                    storage.presign_get(m.final_key, expires_in=ttl) if m.final_key else None
                ),
                template_alignment_json=p.template_alignment_json,
                capture_quality_json=p.capture_quality_json,
                is_active=p.is_active,
                created_at=p.created_at,
            )
        )
    return responses


async def process_submission(
    db: AsyncSession,
    *,
    school_id: UUID,
    teacher: Teacher,
    submission_id: UUID,
    ocr_texts: dict[str, Any] | None,
    request_id: str,
    commit: bool = True,
) -> SubmissionProcessResponse:
    sub, _ = await get_submission_with_access(
        db, school_id=school_id, teacher=teacher, submission_id=submission_id
    )
    if sub.state == SubmissionState.APPROVED:
        raise AppError(
            409,
            "SUBMISSION_ALREADY_APPROVED",
            "Approved submission cannot be re-processed without reopening.",
        )

    active_pages = list(
        (
            await db.scalars(
                select(SubmissionPage)
                .where(
                    SubmissionPage.school_id == school_id,
                    SubmissionPage.submission_id == sub.id,
                    SubmissionPage.is_active.is_(True),
                )
                .order_by(SubmissionPage.page_number.asc())
            )
        ).all()
    )
    if not active_pages:
        raise AppError(
            422,
            "NO_SUBMISSION_PAGES",
            "Attach at least one READY page before processing.",
        )

    # If already PROCESSING with an active MAP_SUBMISSION_PAGES job, return it cleanly
    if sub.state == SubmissionState.PROCESSING:
        active_map_jobs = list(
            (
                await db.scalars(
                    select(AIJob).where(
                        AIJob.school_id == school_id,
                        AIJob.target_entity_type == "submissions",
                        AIJob.target_entity_id == sub.id,
                        AIJob.target_revision == sub.revision,
                        AIJob.kind == TaskKind.MAP_SUBMISSION_PAGES,
                        AIJob.status.in_([JobStatus.QUEUED, JobStatus.CLAIMED, JobStatus.RUNNING]),
                    )
                )
            ).all()
        )
        if active_map_jobs:
            return SubmissionProcessResponse(
                submission_id=sub.id,
                revision=sub.revision,
                state=sub.state,
                job_ids=[j.id for j in active_map_jobs],
            )

    exam_ver = await db.scalar(
        select(ExamVersion).where(
            ExamVersion.school_id == school_id,
            ExamVersion.id == sub.exam_version_id,
        )
    )
    if exam_ver is None:
        raise AppError(409, "EXAM_VERSION_MISSING", "Exam version not found.")

    exam_questions = list(
        (
            await db.scalars(
                select(ExamQuestion)
                .where(
                    ExamQuestion.school_id == school_id,
                    ExamQuestion.exam_version_id == exam_ver.id,
                )
                .order_by(ExamQuestion.display_order.asc(), ExamQuestion.created_at.asc())
            )
        ).all()
    )
    expected_labels = [eq.label for eq in exam_questions]

    prior_map_count = int(
        (
            await db.scalar(
                select(func.count())
                .select_from(AIJob)
                .where(
                    AIJob.school_id == school_id,
                    AIJob.target_entity_type == "submissions",
                    AIJob.target_entity_id == sub.id,
                    AIJob.target_revision == sub.revision,
                    AIJob.kind == TaskKind.MAP_SUBMISSION_PAGES,
                )
            )
        )
        or 0
    )

    max_page_rev = max(p.page_revision for p in active_pages)
    sub.state = SubmissionState.PROCESSING
    sub.etag += 1
    sub.updated_at = datetime.now(timezone.utc)

    job_payload: dict[str, Any] = {
        "submission_id": str(sub.id),
        "submission_revision": sub.revision,
        "capture_mode": sub.capture_mode.value,
        "pages": [
            {
                "page_id": str(p.id),
                "page_number": p.page_number,
                "page_revision": p.page_revision,
                "media_id": str(p.raw_media_id),
            }
            for p in active_pages
        ],
        "template_layout": dict(exam_ver.template_layout_json or {}),
        "expected_labels": expected_labels,
    }
    if ocr_texts is not None:
        job_payload["ocr_texts"] = ocr_texts

    job = await enqueue_job(
        db,
        school_id=school_id,
        kind=TaskKind.MAP_SUBMISSION_PAGES,
        target_queue=TargetQueue.CPU_LOCAL,
        idempotency_key=f"map_pages:{sub.id}:{sub.revision}:p{max_page_rev}:seq{prior_map_count}",
        target_entity_type="submissions",
        target_entity_id=sub.id,
        target_revision=sub.revision,
        payload=job_payload,
        priority=5,
        commit=False,
    )

    await write_audit_log(
        db,
        school_id=school_id,
        actor_type="TEACHER",
        actor_id=teacher.id,
        action="SUBMISSION_PROCESS_START",
        resource_type="submissions",
        resource_id=sub.id,
        revision=sub.revision,
        request_id=request_id,
        metadata={"job_id": str(job.id), "page_count": len(active_pages)},
    )
    if commit:
        await db.commit()

    return SubmissionProcessResponse(
        submission_id=sub.id,
        revision=sub.revision,
        state=sub.state,
        job_ids=[job.id],
    )


async def _load_submission_detail(
    db: AsyncSession,
    storage: StorageBackend,
    sub: Submission,
    *,
    settings: Settings | None = None,
) -> SubmissionDetailResponse:
    cfg = settings or get_settings()
    ttl = cfg.PRESIGN_TTL_SECONDS

    pages = list(
        (
            await db.scalars(
                select(SubmissionPage)
                .where(
                    SubmissionPage.school_id == sub.school_id,
                    SubmissionPage.submission_id == sub.id,
                    SubmissionPage.is_active.is_(True),
                )
                .order_by(SubmissionPage.page_number.asc())
            )
        ).all()
    )
    media_ids = {p.raw_media_id for p in pages} | {
        p.clean_media_id for p in pages if p.clean_media_id is not None
    }
    media_by_id: dict[UUID, MediaObject] = {}
    if media_ids:
        m_rows = (
            await db.scalars(
                select(MediaObject).where(
                    MediaObject.school_id == sub.school_id,
                    MediaObject.id.in_(list(media_ids)),
                )
            )
        ).all()
        media_by_id = {m.id: m for m in m_rows}

    page_responses: list[SubmissionPageResponse] = []
    warnings: list[str] = []
    for p in pages:
        raw_m = media_by_id.get(p.raw_media_id)
        clean_m = media_by_id.get(p.clean_media_id) if p.clean_media_id else None
        raw_url = (
            storage.presign_review(raw_m.final_key, expires_in=ttl)
            if raw_m and raw_m.lifecycle_state == MediaLifecycleState.READY and raw_m.final_key
            else None
        )
        clean_url = (
            storage.presign_review(clean_m.final_key, expires_in=ttl)
            if clean_m and clean_m.lifecycle_state == MediaLifecycleState.READY and clean_m.final_key
            else None
        )
        if p.template_alignment_json and not p.template_alignment_json.get("aligned", True):
            warnings.append(f"Page {p.page_number} alignment warning.")
        page_responses.append(
            SubmissionPageResponse(
                id=p.id,
                school_id=p.school_id,
                submission_id=p.submission_id,
                page_number=p.page_number,
                page_revision=p.page_revision,
                raw_media_id=p.raw_media_id,
                clean_media_id=p.clean_media_id,
                access_url=raw_url,
                clean_access_url=clean_url,
                template_alignment_json=p.template_alignment_json,
                capture_quality_json=p.capture_quality_json,
                is_active=p.is_active,
                created_at=p.created_at,
            )
        )

    eqs = list(
        (
            await db.scalars(
                select(ExamQuestion)
                .where(
                    ExamQuestion.school_id == sub.school_id,
                    ExamQuestion.exam_version_id == sub.exam_version_id,
                )
                .order_by(ExamQuestion.display_order.asc(), ExamQuestion.created_at.asc())
            )
        ).all()
    )
    eq_by_id = {eq.id: eq for eq in eqs}
    eq_order = {eq.id: eq.display_order for eq in eqs}

    answers = list(
        (
            await db.scalars(
                select(Answer).where(
                    Answer.school_id == sub.school_id,
                    Answer.submission_id == sub.id,
                )
            )
        ).all()
    )
    answers.sort(key=lambda a: (eq_order.get(a.exam_question_id, 999999), a.created_at))

    answer_ids = [a.id for a in answers]
    spans_by_ans: dict[UUID, list[AnswerSpanResponse]] = {aid: [] for aid in answer_ids}
    revs_by_ans: dict[UUID, list[AnswerRevisionResponse]] = {aid: [] for aid in answer_ids}
    drafts_by_ans: dict[UUID, list[GradeDraftResponse]] = {aid: [] for aid in answer_ids}
    decs_by_ans: dict[UUID, list[GradeDecisionResponse]] = {aid: [] for aid in answer_ids}

    if answer_ids:
        all_spans = (
            await db.scalars(
                select(AnswerSpan)
                .where(
                    AnswerSpan.school_id == sub.school_id,
                    AnswerSpan.answer_id.in_(answer_ids),
                )
                .order_by(AnswerSpan.span_order.asc(), AnswerSpan.created_at.asc())
            )
        ).all()
        for sp in all_spans:
            spans_by_ans[sp.answer_id].append(_to_span_response(sp))

        all_revs = (
            await db.scalars(
                select(AnswerRevision)
                .where(
                    AnswerRevision.school_id == sub.school_id,
                    AnswerRevision.answer_id.in_(answer_ids),
                )
                .order_by(AnswerRevision.revision_num.asc())
            )
        ).all()
        for rev in all_revs:
            revs_by_ans[rev.answer_id].append(_to_revision_response(rev))

        all_drafts = (
            await db.scalars(
                select(GradeDraft)
                .where(
                    GradeDraft.school_id == sub.school_id,
                    GradeDraft.answer_id.in_(answer_ids),
                )
                .order_by(GradeDraft.created_at.asc())
            )
        ).all()
        for dr in all_drafts:
            drafts_by_ans[dr.answer_id].append(to_grade_draft_response(dr))

        all_decs = (
            await db.scalars(
                select(GradeDecision)
                .where(
                    GradeDecision.school_id == sub.school_id,
                    GradeDecision.answer_id.in_(answer_ids),
                )
                .order_by(GradeDecision.created_at.asc())
            )
        ).all()
        for dec in all_decs:
            decs_by_ans[dec.answer_id].append(to_grade_decision_response(dec))

    reviews = await visual_reviews(db, sub.school_id, answer_ids)
    answer_details: list[AnswerDetailResponse] = []
    for ans in answers:
        eq = eq_by_id.get(ans.exam_question_id)
        q_label = eq.label if eq else str(ans.exam_question_id)
        if ans.mapping_status in (MappingStatus.AMBIGUOUS, MappingStatus.POTENTIALLY_BLANK):
            warnings.append(f"Question {q_label} requires teacher input ({ans.mapping_status.value}).")
        answer_details.append(
            AnswerDetailResponse(
                id=ans.id,
                school_id=ans.school_id,
                submission_id=ans.submission_id,
                exam_question_id=ans.exam_question_id,
                question_label=q_label,
                max_marks=eq.max_marks if eq else 0,
                mark_step=eq.mark_step if eq else 0.5,
                is_required=eq.is_required if eq else True,
                choice_group_id=eq.choice_group_id if eq else None,
                current_revision_num=ans.current_revision_num,
                mapping_status=ans.mapping_status,
                current_draft_id=ans.current_draft_id,
                current_decision_id=ans.current_decision_id,
                etag=ans.etag,
                spans=spans_by_ans[ans.id],
                visual_review=reviews.get(ans.id, []),
                revisions=revs_by_ans[ans.id],
                drafts=drafts_by_ans[ans.id],
                decisions=decs_by_ans[ans.id],
                created_at=ans.created_at,
                updated_at=ans.updated_at,
            )
        )

    summary_map = await _load_submission_summary_map(db, school_id=sub.school_id, subs=[sub])
    base = _to_submission_response(sub, summary=summary_map.get(sub.id))
    return SubmissionDetailResponse(
        **base.model_dump(),
        pages=page_responses,
        answers=answer_details,
        warnings=warnings,
    )


async def get_submission_detail(
    db: AsyncSession,
    storage: StorageBackend,
    *,
    school_id: UUID,
    teacher: Teacher,
    submission_id: UUID,
    settings: Settings | None = None,
) -> SubmissionDetailResponse:
    sub, _ = await get_submission_with_access(
        db, school_id=school_id, teacher=teacher, submission_id=submission_id
    )
    return await _load_submission_detail(db, storage, sub, settings=settings)


async def _load_single_answer_detail(db: AsyncSession, ans: Answer) -> AnswerDetailResponse:
    eq = await db.scalar(
        select(ExamQuestion).where(
            ExamQuestion.school_id == ans.school_id,
            ExamQuestion.id == ans.exam_question_id,
        )
    )
    spans = list(
        (
            await db.scalars(
                select(AnswerSpan)
                .where(AnswerSpan.school_id == ans.school_id, AnswerSpan.answer_id == ans.id)
                .order_by(AnswerSpan.span_order.asc(), AnswerSpan.created_at.asc())
            )
        ).all()
    )
    revs = list(
        (
            await db.scalars(
                select(AnswerRevision)
                .where(
                    AnswerRevision.school_id == ans.school_id,
                    AnswerRevision.answer_id == ans.id,
                )
                .order_by(AnswerRevision.revision_num.asc())
            )
        ).all()
    )
    drafts = list(
        (
            await db.scalars(
                select(GradeDraft)
                .where(GradeDraft.school_id == ans.school_id, GradeDraft.answer_id == ans.id)
                .order_by(GradeDraft.created_at.asc())
            )
        ).all()
    )
    decs = list(
        (
            await db.scalars(
                select(GradeDecision)
                .where(
                    GradeDecision.school_id == ans.school_id,
                    GradeDecision.answer_id == ans.id,
                )
                .order_by(GradeDecision.created_at.asc())
            )
        ).all()
    )
    return AnswerDetailResponse(
        id=ans.id,
        school_id=ans.school_id,
        submission_id=ans.submission_id,
        exam_question_id=ans.exam_question_id,
        question_label=eq.label if eq else str(ans.exam_question_id),
        max_marks=eq.max_marks if eq else 0,
        mark_step=eq.mark_step if eq else 0.5,
        is_required=eq.is_required if eq else True,
        choice_group_id=eq.choice_group_id if eq else None,
        current_revision_num=ans.current_revision_num,
        mapping_status=ans.mapping_status,
        current_draft_id=ans.current_draft_id,
        current_decision_id=ans.current_decision_id,
        etag=ans.etag,
        spans=[_to_span_response(s) for s in spans],
        visual_review=(await visual_reviews(db, ans.school_id, [ans.id])).get(ans.id, []),
        revisions=[_to_revision_response(r) for r in revs],
        drafts=[to_grade_draft_response(d) for d in drafts],
        decisions=[to_grade_decision_response(d) for d in decs],
        created_at=ans.created_at,
        updated_at=ans.updated_at,
    )


async def patch_answer_spans(
    db: AsyncSession,
    *,
    school_id: UUID,
    teacher: Teacher,
    answer_id: UUID,
    payload: AnswerSpansPatchRequest,
    if_match_header: str | None,
    request_id: str,
) -> AnswerDetailResponse:
    ans, sub, _ = await get_answer_with_access(
        db, school_id=school_id, teacher=teacher, answer_id=answer_id
    )
    verify_etag(ans.etag, if_match_header, payload.expected_etag)

    if sub.state == SubmissionState.APPROVED:
        raise AppError(
            409,
            "SUBMISSION_APPROVED",
            "Cannot modify spans on an approved submission.",
        )

    valid_pages = list(
        (
            await db.scalars(
                select(SubmissionPage).where(
                    SubmissionPage.school_id == school_id,
                    SubmissionPage.submission_id == ans.submission_id,
                    SubmissionPage.is_active.is_(True),
                )
            )
        ).all()
    )
    page_by_id = {p.id: p for p in valid_pages}

    if payload.spans is not None:
        for sp_in in payload.spans:
            if sp_in.page_id not in page_by_id:
                raise AppError(
                    422,
                    "INVALID_SPAN_PAGE",
                    f"Page {sp_in.page_id} does not belong to submission {ans.submission_id}.",
                )
        await db.execute(
            delete(AnswerSpan).where(
                AnswerSpan.school_id == school_id,
                AnswerSpan.answer_id == ans.id,
            )
        )
        await db.flush()
        sorted_inputs = sorted(payload.spans, key=lambda s: s.span_order)
        for idx, sp_in in enumerate(sorted_inputs, start=1):
            pg = page_by_id[sp_in.page_id]
            db.add(
                AnswerSpan(
                    school_id=school_id,
                    answer_id=ans.id,
                    submission_id=ans.submission_id,
                    page_id=pg.id,
                    page_revision=sp_in.page_revision or pg.page_revision,
                    span_order=sp_in.span_order or idx,
                    norm_bbox_json=sp_in.norm_bbox.model_dump(mode="json"),
                    source=sp_in.source,
                    is_confirmed=sp_in.is_confirmed,
                )
            )
        span_count = len(sorted_inputs)
    else:
        span_count = int(
            (
                await db.scalar(
                    select(func.count())
                    .select_from(AnswerSpan)
                    .where(
                        AnswerSpan.school_id == school_id,
                        AnswerSpan.answer_id == ans.id,
                    )
                )
            )
            or 0
        )

    if payload.mapping_status is not None:
        if payload.mapping_status == MappingStatus.MAPPED and span_count == 0:
            raise AppError(
                422,
                "SPAN_REQUIRED_FOR_MAPPED",
                "Cannot set mapping_status=MAPPED with zero spans.",
            )
        if payload.mapping_status == MappingStatus.CONFIRMED_BLANK and payload.spans is None:
            await db.execute(
                delete(AnswerSpan).where(
                    AnswerSpan.school_id == school_id,
                    AnswerSpan.answer_id == ans.id,
                )
            )
        ans.mapping_status = payload.mapping_status
    elif payload.spans is not None:
        ans.mapping_status = (
            MappingStatus.MAPPED if span_count > 0 else MappingStatus.CONFIRMED_BLANK
        )

    # Mark dependent grade_drafts stale
    await db.execute(
        update(GradeDraft)
        .where(GradeDraft.school_id == school_id, GradeDraft.answer_id == ans.id)
        .values(is_stale=True)
    )
    now = datetime.now(timezone.utc)
    ans.etag += 1
    ans.updated_at = now
    await db.flush()

    # Recalculate submission NEEDS_INPUT <-> NEEDS_REVIEW
    if sub.state != SubmissionState.PROCESSING:
        all_statuses = list(
            (
                await db.scalars(
                    select(Answer.mapping_status).where(
                        Answer.school_id == school_id,
                        Answer.submission_id == sub.id,
                    )
                )
            ).all()
        )
        has_unresolved = any(
            st in (MappingStatus.AMBIGUOUS, MappingStatus.POTENTIALLY_BLANK)
            for st in all_statuses
        )
        target_state = (
            SubmissionState.NEEDS_INPUT if has_unresolved else SubmissionState.NEEDS_REVIEW
        )
        if sub.state != target_state and sub.state in (
            SubmissionState.NEEDS_INPUT,
            SubmissionState.NEEDS_REVIEW,
            SubmissionState.UPLOADED,
        ):
            sub.state = target_state
            sub.etag += 1
            sub.updated_at = now

    await write_audit_log(
        db,
        school_id=school_id,
        actor_type="TEACHER",
        actor_id=teacher.id,
        action="ANSWER_SPANS_PATCH",
        resource_type="answers",
        resource_id=ans.id,
        revision=ans.current_revision_num,
        request_id=request_id,
        metadata={
            "submission_id": str(sub.id),
            "mapping_status": ans.mapping_status.value,
            "span_count": span_count,
        },
    )
    await db.commit()
    await db.refresh(ans)
    return await _load_single_answer_detail(db, ans)


async def patch_answer_text(
    db: AsyncSession,
    *,
    school_id: UUID,
    teacher: Teacher,
    answer_id: UUID,
    payload: AnswerTextPatchRequest,
    if_match_header: str | None,
    request_id: str,
) -> AnswerDetailResponse:
    ans, sub, _ = await get_answer_with_access(
        db, school_id=school_id, teacher=teacher, answer_id=answer_id
    )
    verify_etag(ans.etag, if_match_header, payload.expected_etag)

    if sub.state == SubmissionState.APPROVED:
        raise AppError(
            409,
            "SUBMISSION_APPROVED",
            "Cannot edit transcript on an approved submission.",
        )

    now = datetime.now(timezone.utc)
    next_rev_num = ans.current_revision_num + 1
    rev = AnswerRevision(
        school_id=school_id,
        answer_id=ans.id,
        revision_num=next_rev_num,
        linked_ocr_run_id=None,
        transcript_text=payload.transcript_text,
        editor_teacher_id=teacher.id,
        edit_reason=payload.edit_reason,
    )
    db.add(rev)

    # Mark dependent grade drafts stale and invalidate unapproved current grade decision (T05)
    await db.execute(
        update(GradeDraft)
        .where(GradeDraft.school_id == school_id, GradeDraft.answer_id == ans.id)
        .values(is_stale=True)
    )
    await db.execute(
        update(GradeDecision)
        .where(
            GradeDecision.school_id == school_id,
            GradeDecision.answer_id == ans.id,
            GradeDecision.is_current.is_(True),
        )
        .values(is_current=False)
    )
    ans.current_decision_id = None
    ans.current_revision_num = next_rev_num
    ans.etag += 1
    ans.updated_at = now

    await write_audit_log(
        db,
        school_id=school_id,
        actor_type="TEACHER",
        actor_id=teacher.id,
        action="ANSWER_TEXT_PATCH",
        resource_type="answers",
        resource_id=ans.id,
        revision=next_rev_num,
        reason=payload.edit_reason,
        request_id=request_id,
        metadata={"submission_id": str(sub.id), "etag": ans.etag},
    )
    await db.commit()
    await db.refresh(ans)
    return await _load_single_answer_detail(db, ans)


async def manual_takeover(
    db: AsyncSession,
    *,
    school_id: UUID,
    teacher: Teacher,
    submission_id: UUID,
    reason: str | None,
    request_id: str,
) -> ManualTakeoverResponse:
    sub, _ = await get_submission_with_access(
        db, school_id=school_id, teacher=teacher, submission_id=submission_id
    )
    if sub.state == SubmissionState.APPROVED:
        raise AppError(
            409,
            "SUBMISSION_APPROVED",
            "Approved submission cannot enter manual takeover.",
        )

    now = datetime.now(timezone.utc)
    eqs = list(
        (
            await db.scalars(
                select(ExamQuestion)
                .where(
                    ExamQuestion.school_id == school_id,
                    ExamQuestion.exam_version_id == sub.exam_version_id,
                )
                .order_by(ExamQuestion.display_order.asc())
            )
        ).all()
    )
    existing_answers = list(
        (
            await db.scalars(
                select(Answer).where(
                    Answer.school_id == school_id,
                    Answer.submission_id == sub.id,
                )
            )
        ).all()
    )
    ans_by_eq = {a.exam_question_id: a for a in existing_answers}

    # Cancel all active QUEUED/CLAIMED/RUNNING jobs for this submission and its answers
    cancel_reason = reason or "Manual teacher offline takeover"
    cancelled_ids: list[UUID] = []

    sub_jobs = list(
        (
            await db.scalars(
                select(AIJob).where(
                    AIJob.school_id == school_id,
                    AIJob.target_entity_type == "submissions",
                    AIJob.target_entity_id == sub.id,
                    AIJob.status.in_([JobStatus.QUEUED, JobStatus.CLAIMED, JobStatus.RUNNING]),
                )
            )
        ).all()
    )
    for j in sub_jobs:
        cancelled_ids.append(j.id)
    await cancel_active_jobs_for_entity(
        db,
        school_id=school_id,
        target_entity_type="submissions",
        target_entity_id=sub.id,
        reason=cancel_reason,
        actor_type="TEACHER",
        actor_id=teacher.id,
        request_id=request_id,
        commit=False,
    )

    for ans in existing_answers:
        ans_jobs = list(
            (
                await db.scalars(
                    select(AIJob).where(
                        AIJob.school_id == school_id,
                        AIJob.target_entity_type == "answers",
                        AIJob.target_entity_id == ans.id,
                        AIJob.status.in_([JobStatus.QUEUED, JobStatus.CLAIMED, JobStatus.RUNNING]),
                    )
                )
            ).all()
        )
        for j in ans_jobs:
            cancelled_ids.append(j.id)
        if ans_jobs:
            await cancel_active_jobs_for_entity(
                db,
                school_id=school_id,
                target_entity_type="answers",
                target_entity_id=ans.id,
                reason=cancel_reason,
                actor_type="TEACHER",
                actor_id=teacher.id,
                request_id=request_id,
                commit=False,
            )

    # Ensure every ExamQuestion has an Answer and at least a revision so offline manual marking works
    for eq in eqs:
        ans = ans_by_eq.get(eq.id)
        if ans is None:
            ans = Answer(
                school_id=school_id,
                submission_id=sub.id,
                exam_question_id=eq.id,
                current_revision_num=1,
                mapping_status=MappingStatus.MAPPED,
                etag=1,
            )
            db.add(ans)
            await db.flush()
            db.add(
                AnswerRevision(
                    school_id=school_id,
                    answer_id=ans.id,
                    revision_num=1,
                    transcript_text="",
                    editor_teacher_id=teacher.id,
                    edit_reason=cancel_reason,
                )
            )
        elif ans.current_revision_num == 0:
            ans.current_revision_num = 1
            ans.etag += 1
            db.add(
                AnswerRevision(
                    school_id=school_id,
                    answer_id=ans.id,
                    revision_num=1,
                    transcript_text="",
                    editor_teacher_id=teacher.id,
                    edit_reason=cancel_reason,
                )
            )

    sub.state = SubmissionState.NEEDS_REVIEW
    sub.etag += 1
    sub.updated_at = now

    await write_audit_log(
        db,
        school_id=school_id,
        actor_type="TEACHER",
        actor_id=teacher.id,
        action="SUBMISSION_MANUAL_TAKEOVER",
        resource_type="submissions",
        resource_id=sub.id,
        revision=sub.revision,
        reason=cancel_reason,
        request_id=request_id,
        metadata={"cancelled_job_count": len(cancelled_ids)},
    )
    await db.commit()
    return ManualTakeoverResponse(
        submission_id=sub.id,
        revision=sub.revision,
        state=sub.state,
        cancelled_job_ids=cancelled_ids,
        etag=sub.etag,
    )


async def _recompute_submission_state_after_job(
    session: AsyncSession,
    sub: Submission,
    *,
    excluding_job_id: UUID | None = None,
) -> None:
    """Transition submission out of PROCESSING once all active map/OCR jobs complete."""
    if sub.state == SubmissionState.APPROVED:
        return

    answer_ids = list(
        (
            await session.scalars(
                select(Answer.id).where(
                    Answer.school_id == sub.school_id,
                    Answer.submission_id == sub.id,
                )
            )
        ).all()
    )

    pending_stmt = select(AIJob.id).where(
        AIJob.school_id == sub.school_id,
        AIJob.kind.in_([TaskKind.MAP_SUBMISSION_PAGES, TaskKind.OCR_HANDWRITING]),
        AIJob.status.in_([JobStatus.QUEUED, JobStatus.CLAIMED, JobStatus.RUNNING]),
    )
    if excluding_job_id is not None:
        pending_stmt = pending_stmt.where(AIJob.id != excluding_job_id)

    entity_filters = [
        and_(
            AIJob.target_entity_type == "submissions",
            AIJob.target_entity_id == sub.id,
            AIJob.target_revision == sub.revision,
        )
    ]
    if answer_ids:
        entity_filters.append(
            and_(
                AIJob.target_entity_type == "answers",
                AIJob.target_entity_id.in_(answer_ids),
            )
        )
    pending_stmt = pending_stmt.where(or_(*entity_filters)).limit(1)

    remaining_job_id = await session.scalar(pending_stmt)
    if remaining_job_id is not None:
        return

    statuses = list(
        (
            await session.scalars(
                select(Answer.mapping_status).where(
                    Answer.school_id == sub.school_id,
                    Answer.submission_id == sub.id,
                )
            )
        ).all()
    )
    page_alignments = list(
        (
            await session.scalars(
                select(SubmissionPage.template_alignment_json).where(
                    SubmissionPage.school_id == sub.school_id,
                    SubmissionPage.submission_id == sub.id,
                    SubmissionPage.is_active.is_(True),
                )
            )
        ).all()
    )
    has_alignment_issue = False
    for al_meta in page_alignments:
        if not isinstance(al_meta, dict):
            continue
        if al_meta.get("aligned") is False:
            has_alignment_issue = True
            break
        warnings = [str(w) for w in (al_meta.get("quality_warnings") or [])]
        if any(
            w.startswith(
                (
                    "paper_version_mismatch",
                    "page_number_mismatch",
                    "page_number_out_of_template_range",
                    "continuation_unlabelled_content",
                    "missing_corner_fiducials",
                    "unreadable_page_identity_strip",
                    "missing_page_download_url",
                )
            )
            for w in warnings
        ):
            has_alignment_issue = True
            break

    has_unresolved = (
        has_alignment_issue
        or (not statuses)
        or any(
            st in (MappingStatus.AMBIGUOUS, MappingStatus.POTENTIALLY_BLANK)
            for st in statuses
        )
    )
    sub.state = SubmissionState.NEEDS_INPUT if has_unresolved else SubmissionState.NEEDS_REVIEW
    sub.etag += 1
    sub.updated_at = datetime.now(timezone.utc)


async def _handle_map_submission_pages_result(
    session: AsyncSession,
    job: AIJob,
    output: dict[str, Any],
    storage: StorageBackend | None,
) -> None:
    parsed = MapPagesResultPayload.model_validate(output)
    if parsed.submission_id != job.target_entity_id:
        raise AppError(409, "RESULT_TARGET_MISMATCH", "Page mapping belongs to another submission.")
    sub = await session.scalar(
        select(Submission).where(
            Submission.school_id == job.school_id,
            Submission.id == parsed.submission_id,
        )
    )
    if sub is None or sub.revision != parsed.submission_revision:
        raise AppError(
            409,
            "STALE_TARGET_REVISION",
            "Submission not found or revision superseded.",
        )

    pages = list(
        (
            await session.scalars(
                select(SubmissionPage).where(
                    SubmissionPage.school_id == job.school_id,
                    SubmissionPage.submission_id == sub.id,
                    SubmissionPage.is_active.is_(True),
                )
            )
        ).all()
    )
    page_by_id = {p.id: p for p in pages}

    if parsed.capture_mode != sub.capture_mode:
        raise AppError(409, "RESULT_TARGET_MISMATCH", "Capture mode has changed.")
    for item in [*parsed.alignments, *(span for a in parsed.suggested_answers for span in a.spans)]:
        page = page_by_id.get(item.page_id)
        if page is None or page.page_revision != item.page_revision:
            raise AppError(409, "RESULT_TARGET_MISMATCH", "Unknown or outdated submission page.")

    for al in parsed.alignments:
        pg = page_by_id.get(al.page_id)
        if pg is not None:
            pg.template_alignment_json = {
                "aligned": al.aligned,
                "homography": al.homography,
                "quality_warnings": al.quality_warnings,
                "is_continuation_page": al.is_continuation_page,
                "continuation_boxes": al.continuation_boxes,
            }

    eqs = list(
        (
            await session.scalars(
                select(ExamQuestion)
                .where(
                    ExamQuestion.school_id == job.school_id,
                    ExamQuestion.exam_version_id == sub.exam_version_id,
                )
                .order_by(ExamQuestion.display_order.asc())
            )
        ).all()
    )
    suggestions_by_label = {
        s.question_label.strip().lower(): s for s in parsed.suggested_answers
    }

    existing_answers = list(
        (
            await session.scalars(
                select(Answer).where(
                    Answer.school_id == job.school_id,
                    Answer.submission_id == sub.id,
                )
            )
        ).all()
    )
    ans_by_eq = {a.exam_question_id: a for a in existing_answers}

    for eq in eqs:
        sug = suggestions_by_label.get(eq.label.strip().lower())
        sug_status = sug.mapping_status if sug else MappingStatus.POTENTIALLY_BLANK
        if parsed.capture_mode == CaptureMode.TEMPLATE_FIRST and sug_status == MappingStatus.MAPPED:
            if sug is None or not sug.spans or not all(sp.is_confirmed for sp in sug.spans):
                sug_status = MappingStatus.AMBIGUOUS

        ans = ans_by_eq.get(eq.id)
        if ans is None:
            ans = Answer(
                school_id=job.school_id,
                submission_id=sub.id,
                exam_question_id=eq.id,
                current_revision_num=0,
                mapping_status=sug_status,
                etag=1,
            )
            session.add(ans)
            await session.flush()
            ans_by_eq[eq.id] = ans
        else:
            ans.mapping_status = sug_status
            ans.etag += 1

        await session.execute(
            delete(AnswerSpan).where(
                AnswerSpan.school_id == job.school_id,
                AnswerSpan.answer_id == ans.id,
            )
        )
        await session.flush()

        valid_spans = []
        if sug is not None:
            for sp in sorted(sug.spans, key=lambda x: x.span_order):
                db_span = AnswerSpan(
                    school_id=job.school_id,
                    answer_id=ans.id,
                    submission_id=sub.id,
                    page_id=sp.page_id,
                    page_revision=sp.page_revision,
                    span_order=sp.span_order,
                    norm_bbox_json=sp.norm_bbox.model_dump(mode="json"),
                    source=sp.source,
                    is_confirmed=sp.is_confirmed,
                )
                session.add(db_span)
                valid_spans.append(db_span)

        if (
            ans.mapping_status == MappingStatus.MAPPED
            and ans.current_revision_num == 0
            and valid_spans
        ):
            ordered_pages: list[SubmissionPage] = []
            seen_pids: set[UUID] = set()
            for sp in valid_spans:
                if sp.page_id not in seen_pids and sp.page_id in page_by_id:
                    seen_pids.add(sp.page_id)
                    ordered_pages.append(page_by_id[sp.page_id])
            first_page = ordered_pages[0]
            ocr_payload = {
                "question_label": eq.label,
                "submission_id": str(sub.id),
                "submission_revision": sub.revision,
                "answer_id": str(ans.id),
                "page_id": str(first_page.id),
                "raw_media_id": str(first_page.raw_media_id),
                "media_ids": [str(p.raw_media_id) for p in ordered_pages],
                "pages": [
                    {
                        "page_id": str(p.id),
                        "media_id": str(p.raw_media_id),
                        "page_number": p.page_number,
                        "page_revision": p.page_revision,
                    }
                    for p in ordered_pages
                ],
                "spans": [
                    {
                        "page_id": str(sp.page_id),
                        "page_revision": sp.page_revision,
                        "span_order": sp.span_order,
                        "norm_bbox": sp.norm_bbox_json,
                    }
                    for sp in valid_spans
                ],
                "text_revision": 1,
            }
            await enqueue_job(
                session,
                school_id=job.school_id,
                kind=TaskKind.OCR_HANDWRITING,
                target_queue=TargetQueue.KAGGLE_GPU,
                idempotency_key=f"ocr_hw:{sub.id}:{sub.revision}:{ans.id}:r0",
                target_entity_type="answers",
                target_entity_id=ans.id,
                target_revision=ans.current_revision_num,
                payload=ocr_payload,
                priority=5,
                commit=False,
            )

    await session.flush()
    await _recompute_submission_state_after_job(session, sub, excluding_job_id=job.id)


async def _handle_ocr_handwriting_result(
    session: AsyncSession,
    job: AIJob,
    output: dict[str, Any],
    storage: StorageBackend | None,
) -> None:
    parsed = OcrResultPayload.model_validate(output)
    answer_id = job.target_entity_id
    expected = job.payload_json or {}
    if (parsed.answer_id is not None and parsed.answer_id != answer_id) or (
        parsed.text_revision is not None and parsed.text_revision != expected.get("text_revision")
    ) or (parsed.page_id is not None and str(parsed.page_id) != expected.get("page_id")):
        raise AppError(409, "RESULT_TARGET_MISMATCH", "OCR result does not match the assigned answer.")
    ans = await session.scalar(
        select(Answer).where(
            Answer.school_id == job.school_id,
            Answer.id == answer_id,
        )
    )
    if ans is None:
        raise AppError(404, "ANSWER_NOT_FOUND", "Target answer not found for OCR result.")

    sub = await session.scalar(
        select(Submission).where(
            Submission.school_id == job.school_id,
            Submission.id == ans.submission_id,
        )
    )
    if sub is None:
        raise AppError(404, "SUBMISSION_NOT_FOUND", "Parent submission not found.")

    # A teacher may have changed the page mapping while OCR was running.
    # The text revision alone does not identify which pixels were processed.
    spans = list((await session.scalars(
        select(AnswerSpan).join(SubmissionPage, SubmissionPage.id == AnswerSpan.page_id).where(
            AnswerSpan.school_id == job.school_id, AnswerSpan.answer_id == ans.id,
            AnswerSpan.submission_id == sub.id, SubmissionPage.submission_id == sub.id,
            SubmissionPage.school_id == job.school_id, SubmissionPage.is_active.is_(True),
            SubmissionPage.page_revision == AnswerSpan.page_revision,
        ).order_by(AnswerSpan.span_order)
    )).all())
    current = [{"page_id": str(span.page_id), "page_revision": span.page_revision,
                "span_order": span.span_order, "norm_bbox": span.norm_bbox_json} for span in spans]
    if (not spans or current != expected.get("spans")
            or str(spans[0].page_id) != expected.get("page_id")
            or str(sub.id) != expected.get("submission_id")
            or sub.revision != expected.get("submission_revision")
            or sub.state == SubmissionState.APPROVED):
        raise AppError(409, "STALE_TARGET_REVISION", "The answer mapping changed during OCR.")
    page_id = spans[0].page_id

    ocr_run = OcrRun(
        school_id=job.school_id,
        submission_page_id=page_id,
        answer_id=ans.id,
        crop_digest=parsed.crop_digest,
        engine=parsed.engine,
        model_revision=parsed.model_revision,
        adapter_revision=parsed.adapter_revision,
        preprocessing_version=parsed.preprocessing_version,
        prompt_version=parsed.prompt_version,
        raw_text=parsed.raw_text,
        warnings_json=list(parsed.warnings or []),
        duration_ms=parsed.duration_ms,
    )
    session.add(ocr_run)
    await session.flush()

    # Only create a new AnswerRevision if no newer teacher edit already exists
    teacher_edit_exists = await session.scalar(
        select(AnswerRevision.id)
        .where(
            AnswerRevision.school_id == job.school_id,
            AnswerRevision.answer_id == ans.id,
            AnswerRevision.editor_teacher_id.is_not(None),
            AnswerRevision.revision_num > (job.target_revision or 0),
        )
        .limit(1)
    )
    if teacher_edit_exists is None:
        next_rev = ans.current_revision_num + 1
        session.add(
            AnswerRevision(
                school_id=job.school_id,
                answer_id=ans.id,
                revision_num=next_rev,
                linked_ocr_run_id=ocr_run.id,
                transcript_text=parsed.raw_text,
                editor_teacher_id=None,
                edit_reason=None,
            )
        )
        await session.execute(
            update(GradeDraft)
            .where(GradeDraft.school_id == job.school_id, GradeDraft.answer_id == ans.id)
            .values(is_stale=True)
        )
        ans.current_revision_num = next_rev
        ans.etag += 1
        ans.updated_at = datetime.now(timezone.utc)

    await session.flush()
    await _recompute_submission_state_after_job(session, sub, excluding_job_id=job.id)


async def _handle_submission_job_failure(
    session: AsyncSession,
    job: AIJob,
    error_code: str,
    error_message: str,
    storage: StorageBackend | None,
) -> None:
    sub: Submission | None = None
    if job.target_entity_type == "submissions":
        sub = await session.scalar(
            select(Submission).where(
                Submission.school_id == job.school_id,
                Submission.id == job.target_entity_id,
            )
        )
    elif job.target_entity_type == "answers":
        ans = await session.scalar(
            select(Answer).where(
                Answer.school_id == job.school_id,
                Answer.id == job.target_entity_id,
            )
        )
        if ans is not None:
            sub = await session.scalar(
                select(Submission).where(
                    Submission.school_id == job.school_id,
                    Submission.id == ans.submission_id,
                )
            )
    if sub is not None:
        await _recompute_submission_state_after_job(session, sub, excluding_job_id=job.id)


def register_handlers() -> None:
    """Register MAP_SUBMISSION_PAGES and OCR_HANDWRITING job handlers idempotently."""
    global _HANDLERS_REGISTERED
    if _HANDLERS_REGISTERED:
        return
    register_job_result_handler(
        TaskKind.MAP_SUBMISSION_PAGES, _handle_map_submission_pages_result
    )
    register_job_result_handler(TaskKind.OCR_HANDWRITING, _handle_ocr_handwriting_result)
    register_job_fail_handler(TaskKind.MAP_SUBMISSION_PAGES, _handle_submission_job_failure)
    register_job_fail_handler(TaskKind.OCR_HANDWRITING, _handle_submission_job_failure)
    _HANDLERS_REGISTERED = True
