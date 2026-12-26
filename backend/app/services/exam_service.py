"""Exam lifecycle, question versioning, rubric key approval, snapshot publish freeze, and print service."""

from __future__ import annotations

from datetime import datetime, timezone
from decimal import Decimal, ROUND_HALF_UP
from typing import Any, Literal
from uuid import UUID

from sqlalchemy import and_, exists, func, or_, select
from sqlalchemy.ext.asyncio import AsyncSession

from backend.app.core.concurrency import verify_etag
from backend.app.core.errors import AppError
from backend.app.db.models import (
    AnswerKey,
    ChoiceGroup,
    Enrolment,
    Exam,
    ExamQuestion,
    ExamRoster,
    ExamVersion,
    MediaObject,
    Question,
    QuestionVersion,
    SchoolClass,
    Subject,
    Teacher,
    TeacherClass,
)
from backend.app.schemas.common import CursorPage, decode_cursor, encode_cursor
from backend.app.schemas.exams import (
    AnswerKeyPutRequest,
    AnswerKeyResponse,
    ChoiceGroupConfig,
    ChoiceGroupResponse,
    ExamCreateRequest,
    ExamDetailResponse,
    ExamPatchRequest,
    ExamPublishRequest,
    ExamPublishResponse,
    ExamQuestionCreateRequest,
    ExamQuestionDeleteResponse,
    ExamQuestionResponse,
    ExamResponse,
    ExamVersionResponse,
    PrintLayoutJsonResponse,
    QuestionPatchRequest,
    QuestionPatchResponse,
)
from backend.app.services.audit_service import write_audit_log
from backend.app.services.auth_service import verify_class_access
from backend.app.services.print_template_service import (
    TEMPLATE_VERSION,
    StudentPrintChoiceGroup,
    StudentPrintQuestion,
    TeacherKeyPrintItem,
    compute_paper_version,
    render_student_paper_pdf,
    render_teacher_key_pdf,
    store_generated_pdf,
)
from backend.app.services.storage_service import StorageBackend
from shared.grading_validator import validate_rubric_definition
from shared.schemas import (
    AttendanceStatus,
    ExamState,
    MediaLifecycleState,
    RubricCriterionDef,
    format_mark,
)


def _to_exam_response(exam: Exam) -> ExamResponse:
    return ExamResponse(
        id=exam.id,
        school_id=exam.school_id,
        class_id=exam.class_id,
        subject_id=exam.subject_id,
        created_by_teacher_id=exam.created_by_teacher_id,
        title=exam.title,
        exam_date=exam.exam_date,
        capture_mode=exam.capture_mode,
        total_marks=exam.total_marks,
        state=exam.state,
        current_version_id=exam.current_version_id,
        latest_release_id=exam.latest_release_id,
        etag=exam.etag,
        created_at=exam.created_at,
        updated_at=exam.updated_at,
    )


def _to_exam_version_response(ver: ExamVersion) -> ExamVersionResponse:
    return ExamVersionResponse(
        id=ver.id,
        exam_id=ver.exam_id,
        paper_revision=ver.paper_revision,
        template_version=ver.template_version,
        capture_mode=ver.capture_mode,
        total_marks=ver.total_marks,
        student_pdf_media_id=ver.student_pdf_media_id,
        teacher_key_pdf_media_id=ver.teacher_key_pdf_media_id,
        template_layout_json=ver.template_layout_json,
        published_by_teacher_id=ver.published_by_teacher_id,
        published_at=ver.published_at,
        created_at=ver.created_at,
    )


def _to_choice_group_response(cg: ChoiceGroup) -> ChoiceGroupResponse:
    return ChoiceGroupResponse(
        id=cg.id,
        exam_version_id=cg.exam_version_id,
        group_code=cg.group_code,
        title=cg.title,
        required_count=cg.required_count,
        total_options=cg.total_options,
        selection_policy=cg.selection_policy,
        created_at=cg.created_at,
    )


def _to_answer_key_response(ak: AnswerKey, question_id: UUID) -> AnswerKeyResponse:
    return AnswerKeyResponse(
        id=ak.id,
        school_id=ak.school_id,
        question_id=question_id,
        question_version_id=ak.question_version_id,
        key_version=ak.key_version,
        source=ak.source,
        reference_text=ak.reference_text,
        supporting_media_id=ak.supporting_media_id,
        criteria=[RubricCriterionDef.model_validate(c) for c in ak.criteria_json],
        is_approved=ak.is_approved,
        approved_by_teacher_id=ak.approved_by_teacher_id,
        approved_at=ak.approved_at,
        created_by_teacher_id=ak.created_by_teacher_id,
        created_at=ak.created_at,
    )


def _to_exam_question_response(
    eq: ExamQuestion,
    *,
    choice_group_code: str | None = None,
    latest_answer_key: AnswerKeyResponse | None = None,
) -> ExamQuestionResponse:
    criteria = (
        [RubricCriterionDef.model_validate(c) for c in eq.criteria_json]
        if eq.criteria_json is not None
        else None
    )
    return ExamQuestionResponse(
        id=eq.id,
        school_id=eq.school_id,
        exam_version_id=eq.exam_version_id,
        source_question_id=eq.source_question_id,
        source_question_version_id=eq.source_question_version_id,
        pinned_answer_key_id=eq.pinned_answer_key_id,
        choice_group_id=eq.choice_group_id,
        choice_group_code=choice_group_code,
        display_order=eq.display_order,
        label=eq.label,
        subpart=eq.subpart,
        prompt_text=eq.prompt_text,
        diagram_media_id=eq.diagram_media_id,
        max_marks=eq.max_marks,
        mark_step=eq.mark_step,
        criteria=criteria,
        is_required=eq.is_required,
        latest_answer_key=latest_answer_key,
        created_at=eq.created_at,
    )


async def _validate_ready_media(
    db: AsyncSession,
    *,
    school_id: UUID,
    media_id: UUID,
) -> MediaObject:
    media = await db.scalar(
        select(MediaObject).where(
            MediaObject.school_id == school_id,
            MediaObject.id == media_id,
        )
    )
    if media is None:
        raise AppError(404, "MEDIA_NOT_FOUND", "Referenced media object was not found.")
    if media.lifecycle_state != MediaLifecycleState.READY:
        raise AppError(
            409,
            "MEDIA_NOT_READY",
            f"Referenced media {media_id} is in state {media.lifecycle_state.value}.",
        )
    return media


async def _get_exam_with_access(
    db: AsyncSession,
    *,
    school_id: UUID,
    teacher: Teacher,
    exam_id: UUID,
) -> Exam:
    exam = await db.scalar(
        select(Exam).where(
            Exam.school_id == school_id,
            Exam.id == exam_id,
        )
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


async def _verify_question_access(
    db: AsyncSession,
    *,
    school_id: UUID,
    teacher: Teacher,
    question: Question,
) -> list[tuple[ExamQuestion, ExamVersion, Exam]]:
    """Verify teacher has ownership or class+subject access to all linked exams for question."""
    links = list(
        (
            await db.execute(
                select(ExamQuestion, ExamVersion, Exam)
                .join(
                    ExamVersion,
                    (ExamVersion.school_id == ExamQuestion.school_id)
                    & (ExamVersion.id == ExamQuestion.exam_version_id),
                )
                .join(
                    Exam,
                    (Exam.school_id == ExamVersion.school_id)
                    & (Exam.id == ExamVersion.exam_id),
                )
                .where(
                    ExamQuestion.school_id == school_id,
                    ExamQuestion.source_question_id == question.id,
                )
            )
        ).all()
    )

    if links:
        seen_pairs: set[tuple[UUID, UUID]] = set()
        for _, _, exam in links:
            pair = (exam.class_id, exam.subject_id)
            if pair in seen_pairs:
                continue
            await verify_class_access(
                db,
                school_id=school_id,
                teacher=teacher,
                class_id=exam.class_id,
                subject_id=exam.subject_id,
                allow_admin=False,
            )
            seen_pairs.add(pair)
    elif question.owner_teacher_id != teacher.id:
        raise AppError(403, "QUESTION_ACCESS_DENIED", "You do not have access to this question.")

    return links


async def _load_exam_detail(db: AsyncSession, exam: Exam) -> ExamDetailResponse:
    version: ExamVersion | None = None
    if exam.current_version_id is not None:
        version = await db.scalar(
            select(ExamVersion).where(
                ExamVersion.school_id == exam.school_id,
                ExamVersion.id == exam.current_version_id,
            )
        )

    choice_groups: list[ChoiceGroup] = []
    exam_questions: list[ExamQuestion] = []
    roster_count = 0

    if version is not None:
        choice_groups = list(
            (
                await db.scalars(
                    select(ChoiceGroup)
                    .where(
                        ChoiceGroup.school_id == exam.school_id,
                        ChoiceGroup.exam_version_id == version.id,
                    )
                    .order_by(ChoiceGroup.group_code.asc())
                )
            ).all()
        )
        exam_questions = list(
            (
                await db.scalars(
                    select(ExamQuestion)
                    .where(
                        ExamQuestion.school_id == exam.school_id,
                        ExamQuestion.exam_version_id == version.id,
                    )
                    .order_by(ExamQuestion.display_order.asc(), ExamQuestion.created_at.asc())
                )
            ).all()
        )
        roster_count = int(
            (
                await db.scalar(
                    select(func.count())
                    .select_from(ExamRoster)
                    .where(
                        ExamRoster.school_id == exam.school_id,
                        ExamRoster.exam_version_id == version.id,
                    )
                )
            )
            or 0
        )

    cg_code_by_id = {cg.id: cg.group_code for cg in choice_groups}

    # Resolve latest/pinned AnswerKey per ExamQuestion
    q_responses: list[ExamQuestionResponse] = []
    for eq in exam_questions:
        ak_resp: AnswerKeyResponse | None = None
        if eq.pinned_answer_key_id is not None:
            ak = await db.scalar(
                select(AnswerKey).where(
                    AnswerKey.school_id == exam.school_id,
                    AnswerKey.id == eq.pinned_answer_key_id,
                )
            )
            if ak is not None and eq.source_question_id is not None:
                ak_resp = _to_answer_key_response(ak, eq.source_question_id)
        elif eq.source_question_version_id is not None and eq.source_question_id is not None:
            ak = await db.scalar(
                select(AnswerKey)
                .where(
                    AnswerKey.school_id == exam.school_id,
                    AnswerKey.question_version_id == eq.source_question_version_id,
                )
                .order_by(AnswerKey.key_version.desc())
                .limit(1)
            )
            if ak is not None:
                ak_resp = _to_answer_key_response(ak, eq.source_question_id)

        q_responses.append(
            _to_exam_question_response(
                eq,
                choice_group_code=cg_code_by_id.get(eq.choice_group_id) if eq.choice_group_id else None,
                latest_answer_key=ak_resp,
            )
        )

    base = _to_exam_response(exam)
    return ExamDetailResponse(
        **base.model_dump(),
        current_version=_to_exam_version_response(version) if version is not None else None,
        choice_groups=[_to_choice_group_response(cg) for cg in choice_groups],
        questions=q_responses,
        roster_count=roster_count,
    )


async def list_exams(
    db: AsyncSession,
    *,
    school_id: UUID,
    teacher: Teacher,
    class_id: UUID | None = None,
    subject_id: UUID | None = None,
    state: ExamState | None = None,
    cursor: str | None = None,
    limit: int = 50,
) -> CursorPage[ExamResponse]:
    assigned_exists = exists(
        select(TeacherClass.id).where(
            TeacherClass.school_id == Exam.school_id,
            TeacherClass.teacher_id == teacher.id,
            TeacherClass.class_id == Exam.class_id,
            TeacherClass.subject_id == Exam.subject_id,
        )
    )
    stmt = select(Exam).where(
        Exam.school_id == school_id,
        assigned_exists,
    )
    if class_id is not None:
        stmt = stmt.where(Exam.class_id == class_id)
    if subject_id is not None:
        stmt = stmt.where(Exam.subject_id == subject_id)
    if state is not None:
        stmt = stmt.where(Exam.state == state)

    if cursor:
        ts, eid = decode_cursor(cursor)
        stmt = stmt.where(
            or_(
                Exam.created_at > ts,
                and_(Exam.created_at == ts, Exam.id > eid),
            )
        )
    stmt = stmt.order_by(Exam.created_at.asc(), Exam.id.asc()).limit(limit + 1)
    rows = list((await db.scalars(stmt)).all())
    has_more = len(rows) > limit
    page = rows[:limit]
    next_cursor = encode_cursor(page[-1].created_at, page[-1].id) if has_more and page else None
    return CursorPage(
        items=[_to_exam_response(e) for e in page],
        next_cursor=next_cursor,
    )


async def create_exam(
    db: AsyncSession,
    *,
    school_id: UUID,
    teacher: Teacher,
    payload: ExamCreateRequest,
    request_id: str,
) -> ExamResponse:
    subject = await db.scalar(
        select(Subject).where(
            Subject.school_id == school_id,
            Subject.id == payload.subject_id,
        )
    )
    if subject is None:
        raise AppError(404, "SUBJECT_NOT_FOUND", "Subject not found.")

    await verify_class_access(
        db,
        school_id=school_id,
        teacher=teacher,
        class_id=payload.class_id,
        subject_id=payload.subject_id,
        allow_admin=False,
    )

    if payload.total_marks is not None and payload.total_marks <= Decimal("0"):
        raise AppError(422, "INVALID_TOTAL_MARKS", "total_marks must be greater than 0.")

    total_marks = payload.total_marks if payload.total_marks is not None else Decimal("0.00")

    exam = Exam(
        school_id=school_id,
        class_id=payload.class_id,
        subject_id=payload.subject_id,
        created_by_teacher_id=teacher.id,
        title=payload.title.strip(),
        exam_date=payload.exam_date,
        capture_mode=payload.capture_mode,
        total_marks=total_marks,
        state=ExamState.DRAFT,
        etag=1,
    )
    db.add(exam)
    await db.flush()

    draft_version = ExamVersion(
        school_id=school_id,
        exam_id=exam.id,
        paper_revision=1,
        template_version=TEMPLATE_VERSION,
        capture_mode=exam.capture_mode,
        total_marks=exam.total_marks,
    )
    db.add(draft_version)
    await db.flush()
    exam.current_version_id = draft_version.id

    await write_audit_log(
        db,
        school_id=school_id,
        actor_type="TEACHER",
        actor_id=teacher.id,
        action="EXAM_CREATE",
        resource_type="exams",
        resource_id=exam.id,
        revision=1,
        request_id=request_id,
        metadata={
            "class_id": str(payload.class_id),
            "subject_id": str(payload.subject_id),
            "capture_mode": exam.capture_mode.value,
        },
    )
    await db.commit()
    await db.refresh(exam)
    return _to_exam_response(exam)


async def get_exam_detail(
    db: AsyncSession,
    *,
    school_id: UUID,
    teacher: Teacher,
    exam_id: UUID,
) -> ExamDetailResponse:
    exam = await _get_exam_with_access(
        db, school_id=school_id, teacher=teacher, exam_id=exam_id
    )
    return await _load_exam_detail(db, exam)


async def _upsert_choice_groups(
    db: AsyncSession,
    *,
    school_id: UUID,
    exam_version_id: UUID,
    configs: list[ChoiceGroupConfig],
) -> None:
    for cfg in configs:
        code = cfg.group_code.strip()
        cg = await db.scalar(
            select(ChoiceGroup).where(
                ChoiceGroup.school_id == school_id,
                ChoiceGroup.exam_version_id == exam_version_id,
                ChoiceGroup.group_code == code,
            )
        )
        if cg is None:
            cg = ChoiceGroup(
                school_id=school_id,
                exam_version_id=exam_version_id,
                group_code=code,
                title=(cfg.title or code).strip(),
                required_count=cfg.required_count,
                total_options=0,
                selection_policy=cfg.selection_policy,
            )
            db.add(cg)
        else:
            if cfg.title is not None:
                cg.title = cfg.title.strip()
            cg.required_count = cfg.required_count
            cg.selection_policy = cfg.selection_policy
    await db.flush()


async def patch_exam(
    db: AsyncSession,
    *,
    school_id: UUID,
    teacher: Teacher,
    exam_id: UUID,
    payload: ExamPatchRequest,
    if_match_header: str | None,
    request_id: str,
) -> ExamDetailResponse:
    exam = await _get_exam_with_access(
        db, school_id=school_id, teacher=teacher, exam_id=exam_id
    )
    verify_etag(exam.etag, if_match_header, payload.expected_etag)

    if exam.state != ExamState.DRAFT:
        raise AppError(
            409,
            "EXAM_NOT_DRAFT",
            f"Exam is in state {exam.state.value}; structural edits are blocked after publishing.",
        )

    draft_version = await db.scalar(
        select(ExamVersion).where(
            ExamVersion.school_id == school_id,
            ExamVersion.id == exam.current_version_id,
        )
    )
    if draft_version is None:
        raise AppError(409, "EXAM_VERSION_MISSING", "Draft exam version not found.")

    if payload.title is not None:
        exam.title = payload.title.strip()
    if payload.exam_date is not None:
        exam.exam_date = payload.exam_date
    if payload.capture_mode is not None:
        exam.capture_mode = payload.capture_mode
        draft_version.capture_mode = payload.capture_mode
    if payload.total_marks is not None:
        if payload.total_marks <= Decimal("0"):
            raise AppError(422, "INVALID_TOTAL_MARKS", "total_marks must be greater than 0.")
        exam.total_marks = payload.total_marks
        draft_version.total_marks = payload.total_marks

    if payload.choice_groups is not None:
        await _upsert_choice_groups(
            db,
            school_id=school_id,
            exam_version_id=draft_version.id,
            configs=payload.choice_groups,
        )

    exam.etag += 1
    exam.updated_at = datetime.now(timezone.utc)

    await write_audit_log(
        db,
        school_id=school_id,
        actor_type="TEACHER",
        actor_id=teacher.id,
        action="EXAM_PATCH",
        resource_type="exams",
        resource_id=exam.id,
        revision=draft_version.paper_revision,
        request_id=request_id,
        metadata={"etag": exam.etag},
    )
    await db.commit()
    await db.refresh(exam)
    return await _load_exam_detail(db, exam)


async def add_exam_question(
    db: AsyncSession,
    *,
    school_id: UUID,
    teacher: Teacher,
    exam_id: UUID,
    payload: ExamQuestionCreateRequest,
    if_match_header: str | None,
    request_id: str,
) -> tuple[int, ExamQuestionResponse]:
    exam = await _get_exam_with_access(
        db, school_id=school_id, teacher=teacher, exam_id=exam_id
    )
    verify_etag(exam.etag, if_match_header)

    if exam.state != ExamState.DRAFT:
        raise AppError(
            409,
            "EXAM_NOT_DRAFT",
            f"Cannot add questions when exam is in state {exam.state.value}.",
        )

    if payload.max_marks <= Decimal("0"):
        raise AppError(422, "INVALID_MARKS", "Question max_marks must be > 0.")
    if payload.mark_step <= Decimal("0"):
        raise AppError(422, "INVALID_MARK_STEP", "Question mark_step must be > 0.")
    if (payload.max_marks % payload.mark_step) != Decimal("0"):
        raise AppError(
            422,
            "INVALID_MARK_STEP",
            f"Question max_marks ({payload.max_marks}) must be divisible by mark_step ({payload.mark_step}).",
        )

    if payload.diagram_media_id is not None:
        await _validate_ready_media(
            db, school_id=school_id, media_id=payload.diagram_media_id
        )

    draft_version = await db.scalar(
        select(ExamVersion).where(
            ExamVersion.school_id == school_id,
            ExamVersion.id == exam.current_version_id,
        )
    )
    if draft_version is None:
        raise AppError(409, "EXAM_VERSION_MISSING", "Draft exam version not found.")

    clean_label = payload.label.strip()
    existing_labels = (
        await db.scalars(
            select(ExamQuestion.label).where(
                ExamQuestion.school_id == school_id,
                ExamQuestion.exam_version_id == draft_version.id,
            )
        )
    ).all()
    if any(lbl.strip().lower() == clean_label.lower() for lbl in existing_labels):
        raise AppError(
            409,
            "QUESTION_LABEL_EXISTS",
            f"Question label {clean_label!r} already exists on this exam.",
        )

    choice_group: ChoiceGroup | None = None
    if payload.choice_group_code is not None and payload.choice_group_code.strip():
        gcode = payload.choice_group_code.strip()
        choice_group = await db.scalar(
            select(ChoiceGroup).where(
                ChoiceGroup.school_id == school_id,
                ChoiceGroup.exam_version_id == draft_version.id,
                ChoiceGroup.group_code == gcode,
            )
        )
        if choice_group is None:
            choice_group = ChoiceGroup(
                school_id=school_id,
                exam_version_id=draft_version.id,
                group_code=gcode,
                title=(payload.choice_group_title or gcode).strip(),
                required_count=payload.choice_group_required_count or 1,
                total_options=1,
                selection_policy=payload.choice_group_selection_policy or "BEST_K",
            )
            db.add(choice_group)
            await db.flush()
        else:
            choice_group.total_options += 1
            if payload.choice_group_title is not None:
                choice_group.title = payload.choice_group_title.strip()
            if payload.choice_group_required_count is not None:
                choice_group.required_count = payload.choice_group_required_count
            if payload.choice_group_selection_policy is not None:
                choice_group.selection_policy = payload.choice_group_selection_policy
            await db.flush()
        is_required = payload.is_required if payload.is_required is not None else False
    else:
        is_required = payload.is_required if payload.is_required is not None else True

    if payload.display_order is not None:
        display_order = payload.display_order
    else:
        max_order = await db.scalar(
            select(func.max(ExamQuestion.display_order)).where(
                ExamQuestion.school_id == school_id,
                ExamQuestion.exam_version_id == draft_version.id,
            )
        )
        display_order = int(max_order or 0) + 1

    question = Question(
        school_id=school_id,
        owner_teacher_id=teacher.id,
        question_bank_id=None,
    )
    db.add(question)
    await db.flush()

    qv = QuestionVersion(
        school_id=school_id,
        question_id=question.id,
        version_num=1,
        label=clean_label,
        prompt_text=payload.prompt_text.strip(),
        question_type=payload.question_type.strip(),
        topic=payload.topic.strip() if payload.topic else None,
        difficulty=payload.difficulty.strip() if payload.difficulty else None,
        bloom_level=payload.bloom_level.strip() if payload.bloom_level else None,
        max_marks=payload.max_marks,
        mark_step=payload.mark_step,
        media_id=payload.diagram_media_id,
        status="DRAFT",
        is_bank_approved=False,
        created_by_teacher_id=teacher.id,
    )
    db.add(qv)
    await db.flush()
    question.current_version_id = qv.id

    eq = ExamQuestion(
        school_id=school_id,
        exam_version_id=draft_version.id,
        source_question_id=question.id,
        source_question_version_id=qv.id,
        pinned_answer_key_id=None,
        choice_group_id=choice_group.id if choice_group else None,
        display_order=display_order,
        label=clean_label,
        subpart=payload.subpart.strip() if payload.subpart else None,
        prompt_text=qv.prompt_text,
        diagram_media_id=payload.diagram_media_id,
        max_marks=payload.max_marks,
        mark_step=payload.mark_step,
        criteria_json=None,
        is_required=is_required,
    )
    db.add(eq)
    await db.flush()

    exam.etag += 1
    exam.updated_at = datetime.now(timezone.utc)

    await write_audit_log(
        db,
        school_id=school_id,
        actor_type="TEACHER",
        actor_id=teacher.id,
        action="EXAM_QUESTION_ADD",
        resource_type="exam_questions",
        resource_id=eq.id,
        revision=draft_version.paper_revision,
        request_id=request_id,
        metadata={"exam_id": str(exam.id), "question_id": str(question.id), "label": clean_label},
    )
    await db.commit()
    await db.refresh(eq)
    return exam.etag, _to_exam_question_response(
        eq,
        choice_group_code=choice_group.group_code if choice_group else None,
    )


async def delete_exam_question(
    db: AsyncSession,
    *,
    school_id: UUID,
    teacher: Teacher,
    exam_id: UUID,
    exam_question_id: UUID,
    if_match_header: str | None,
    request_id: str,
) -> tuple[int, ExamQuestionDeleteResponse]:
    exam = await _get_exam_with_access(
        db, school_id=school_id, teacher=teacher, exam_id=exam_id
    )
    verify_etag(exam.etag, if_match_header)

    if exam.state != ExamState.DRAFT:
        raise AppError(
            409,
            "EXAM_NOT_DRAFT",
            f"Cannot delete questions when exam is in state {exam.state.value}.",
        )

    if exam.current_version_id is None:
        raise AppError(409, "EXAM_VERSION_MISSING", "Draft exam version not found.")

    eq = await db.scalar(
        select(ExamQuestion).where(
            ExamQuestion.school_id == school_id,
            ExamQuestion.exam_version_id == exam.current_version_id,
            ExamQuestion.id == exam_question_id,
        )
    )
    if eq is None:
        raise AppError(404, "EXAM_QUESTION_NOT_FOUND", "Exam question not found.")

    cg_id = eq.choice_group_id
    deleted_label = eq.label
    await db.delete(eq)
    await db.flush()

    if cg_id is not None:
        remaining = int(
            (
                await db.scalar(
                    select(func.count(ExamQuestion.id)).where(
                        ExamQuestion.school_id == school_id,
                        ExamQuestion.choice_group_id == cg_id,
                    )
                )
            )
            or 0
        )
        cg = await db.scalar(
            select(ChoiceGroup).where(
                ChoiceGroup.school_id == school_id,
                ChoiceGroup.id == cg_id,
            )
        )
        if cg is not None:
            if remaining <= 0:
                await db.delete(cg)
            else:
                cg.total_options = remaining

    exam.etag += 1
    exam.updated_at = datetime.now(timezone.utc)

    await write_audit_log(
        db,
        school_id=school_id,
        actor_type="TEACHER",
        actor_id=teacher.id,
        action="EXAM_QUESTION_DELETE",
        resource_type="exam_questions",
        resource_id=exam_question_id,
        revision=None,
        request_id=request_id,
        metadata={"exam_id": str(exam.id), "label": deleted_label, "etag": exam.etag},
    )
    await db.commit()
    return exam.etag, ExamQuestionDeleteResponse(
        deleted_exam_question_id=exam_question_id,
        exam_id=exam.id,
        etag=exam.etag,
    )


async def patch_question(
    db: AsyncSession,
    *,
    school_id: UUID,
    teacher: Teacher,
    question_id: UUID,
    payload: QuestionPatchRequest,
    request_id: str,
) -> QuestionPatchResponse:
    """Create a new question_versions row and update DRAFT exam links only; reject published edits (409)."""
    question = await db.scalar(
        select(Question).where(
            Question.school_id == school_id,
            Question.id == question_id,
        )
    )
    if question is None:
        raise AppError(404, "QUESTION_NOT_FOUND", "Question not found.")

    links = await _verify_question_access(
        db, school_id=school_id, teacher=teacher, question=question
    )

    draft_links = [link for link in links if link[2].state == ExamState.DRAFT]
    frozen_links = [link for link in links if link[2].state != ExamState.DRAFT]

    if payload.exam_id is not None:
        matching_target = [link for link in links if link[2].id == payload.exam_id]
        if not matching_target:
            raise AppError(404, "EXAM_QUESTION_NOT_FOUND", "Question is not linked to target exam.")
        if any(link[2].state != ExamState.DRAFT for link in matching_target):
            raise AppError(
                409,
                "QUESTION_FROZEN_IN_PUBLISHED_EXAM",
                "Cannot edit question on a published, marking, or closed exam.",
            )
        draft_links = matching_target
    elif frozen_links and not draft_links:
        raise AppError(
            409,
            "QUESTION_FROZEN_IN_PUBLISHED_EXAM",
            "Cannot edit question frozen in a published, marking, or closed exam.",
        )

    current_qv = await db.scalar(
        select(QuestionVersion).where(
            QuestionVersion.school_id == school_id,
            QuestionVersion.id == question.current_version_id,
        )
    )
    if current_qv is None:
        raise AppError(404, "QUESTION_VERSION_NOT_FOUND", "Current question version not found.")

    new_label = payload.label.strip() if payload.label is not None else current_qv.label
    new_prompt = payload.prompt_text.strip() if payload.prompt_text is not None else current_qv.prompt_text
    new_type = payload.question_type.strip() if payload.question_type is not None else current_qv.question_type
    new_topic = payload.topic.strip() if payload.topic is not None else current_qv.topic
    new_diff = payload.difficulty.strip() if payload.difficulty is not None else current_qv.difficulty
    new_bloom = payload.bloom_level.strip() if payload.bloom_level is not None else current_qv.bloom_level
    new_max = payload.max_marks if payload.max_marks is not None else current_qv.max_marks
    new_step = payload.mark_step if payload.mark_step is not None else current_qv.mark_step
    new_media_id = payload.diagram_media_id if payload.diagram_media_id is not None else current_qv.media_id

    if new_max <= Decimal("0"):
        raise AppError(422, "INVALID_MARKS", "Question max_marks must be > 0.")
    if new_step <= Decimal("0"):
        raise AppError(422, "INVALID_MARK_STEP", "Question mark_step must be > 0.")
    if (new_max % new_step) != Decimal("0"):
        raise AppError(
            422,
            "INVALID_MARK_STEP",
            f"Question max_marks ({new_max}) must be divisible by mark_step ({new_step}).",
        )
    if payload.diagram_media_id is not None:
        await _validate_ready_media(db, school_id=school_id, media_id=payload.diagram_media_id)

    # Check label conflicts on affected draft exam versions
    for eq, ver, _ in draft_links:
        if new_label.lower() != eq.label.strip().lower():
            other_labels = (
                await db.scalars(
                    select(ExamQuestion.label).where(
                        ExamQuestion.school_id == school_id,
                        ExamQuestion.exam_version_id == ver.id,
                        ExamQuestion.id != eq.id,
                    )
                )
            ).all()
            if any(lbl.strip().lower() == new_label.lower() for lbl in other_labels):
                raise AppError(
                    409,
                    "QUESTION_LABEL_EXISTS",
                    f"Question label {new_label!r} already exists on draft exam.",
                )

    max_ver = await db.scalar(
        select(func.max(QuestionVersion.version_num)).where(
            QuestionVersion.school_id == school_id,
            QuestionVersion.question_id == question.id,
        )
    )
    new_qv = QuestionVersion(
        school_id=school_id,
        question_id=question.id,
        version_num=int(max_ver or 0) + 1,
        label=new_label,
        prompt_text=new_prompt,
        question_type=new_type,
        topic=new_topic,
        difficulty=new_diff,
        bloom_level=new_bloom,
        max_marks=new_max,
        mark_step=new_step,
        media_id=new_media_id,
        source_page_ref=current_qv.source_page_ref,
        source_bbox_json=current_qv.source_bbox_json,
        status="DRAFT",
        is_bank_approved=current_qv.is_bank_approved,
        created_by_teacher_id=teacher.id,
    )
    db.add(new_qv)
    await db.flush()
    question.current_version_id = new_qv.id

    updated_eq_ids: list[UUID] = []
    now = datetime.now(timezone.utc)
    touched_exams: set[UUID] = set()
    for eq, ver, exam in draft_links:
        eq.source_question_version_id = new_qv.id
        eq.label = new_label
        eq.prompt_text = new_prompt
        eq.max_marks = new_max
        eq.mark_step = new_step
        eq.diagram_media_id = new_media_id
        if payload.subpart is not None:
            eq.subpart = payload.subpart.strip()
        if payload.display_order is not None:
            eq.display_order = payload.display_order
        if payload.is_required is not None:
            eq.is_required = payload.is_required
        if payload.choice_group_code is not None:
            gcode = payload.choice_group_code.strip()
            if gcode == "":
                eq.choice_group_id = None
            else:
                cg = await db.scalar(
                    select(ChoiceGroup).where(
                        ChoiceGroup.school_id == school_id,
                        ChoiceGroup.exam_version_id == ver.id,
                        ChoiceGroup.group_code == gcode,
                    )
                )
                if cg is None:
                    cg = ChoiceGroup(
                        school_id=school_id,
                        exam_version_id=ver.id,
                        group_code=gcode,
                        title=gcode,
                        required_count=1,
                        total_options=1,
                        selection_policy="BEST_K",
                    )
                    db.add(cg)
                    await db.flush()
                eq.choice_group_id = cg.id
                if payload.is_required is None:
                    eq.is_required = False
        # New question version requires a key attached/approved on the new version
        eq.pinned_answer_key_id = None
        eq.criteria_json = None
        updated_eq_ids.append(eq.id)
        if exam.id not in touched_exams:
            exam.etag += 1
            exam.updated_at = now
            touched_exams.add(exam.id)

    await write_audit_log(
        db,
        school_id=school_id,
        actor_type="TEACHER",
        actor_id=teacher.id,
        action="QUESTION_PATCH",
        resource_type="questions",
        resource_id=question.id,
        revision=new_qv.version_num,
        request_id=request_id,
        metadata={"updated_draft_exam_questions": [str(eid) for eid in updated_eq_ids]},
    )
    await db.commit()
    await db.refresh(new_qv)

    return QuestionPatchResponse(
        question_id=question.id,
        question_version_id=new_qv.id,
        version_num=new_qv.version_num,
        label=new_qv.label,
        prompt_text=new_qv.prompt_text,
        question_type=new_qv.question_type,
        topic=new_qv.topic,
        difficulty=new_qv.difficulty,
        bloom_level=new_qv.bloom_level,
        max_marks=new_qv.max_marks,
        mark_step=new_qv.mark_step,
        media_id=new_qv.media_id,
        status=new_qv.status,
        updated_draft_exam_question_ids=updated_eq_ids,
        created_at=new_qv.created_at,
    )


async def put_question_answer_key(
    db: AsyncSession,
    *,
    school_id: UUID,
    teacher: Teacher,
    question_id: UUID,
    payload: AnswerKeyPutRequest,
    request_id: str,
) -> AnswerKeyResponse:
    question = await db.scalar(
        select(Question).where(
            Question.school_id == school_id,
            Question.id == question_id,
        )
    )
    if question is None:
        raise AppError(404, "QUESTION_NOT_FOUND", "Question not found.")

    await _verify_question_access(
        db, school_id=school_id, teacher=teacher, question=question
    )

    qv = await db.scalar(
        select(QuestionVersion).where(
            QuestionVersion.school_id == school_id,
            QuestionVersion.id == question.current_version_id,
        )
    )
    if qv is None:
        raise AppError(404, "QUESTION_VERSION_NOT_FOUND", "Question version not found.")

    try:
        validate_rubric_definition(payload.criteria, qv.max_marks, qv.mark_step)
    except ValueError as exc:
        raise AppError(422, "INVALID_RUBRIC", str(exc)) from exc

    if payload.supporting_media_id is not None:
        await _validate_ready_media(
            db, school_id=school_id, media_id=payload.supporting_media_id
        )

    max_key_ver = await db.scalar(
        select(func.max(AnswerKey.key_version)).where(
            AnswerKey.school_id == school_id,
            AnswerKey.question_version_id == qv.id,
        )
    )
    next_ver = int(max_key_ver or 0) + 1
    criteria_json = [c.model_dump(mode="json") for c in payload.criteria]

    ak = AnswerKey(
        school_id=school_id,
        question_version_id=qv.id,
        key_version=next_ver,
        source=payload.source,
        reference_text=payload.reference_text.strip(),
        supporting_media_id=payload.supporting_media_id,
        criteria_json=criteria_json,
        is_approved=False,
        approved_by_teacher_id=None,
        approved_at=None,
        created_by_teacher_id=teacher.id,
    )
    db.add(ak)
    await db.flush()

    await write_audit_log(
        db,
        school_id=school_id,
        actor_type="TEACHER",
        actor_id=teacher.id,
        action="ANSWER_KEY_PUT",
        resource_type="answer_keys",
        resource_id=ak.id,
        revision=ak.key_version,
        request_id=request_id,
        metadata={"question_id": str(question.id), "question_version_id": str(qv.id)},
    )
    await db.commit()
    await db.refresh(ak)
    return _to_answer_key_response(ak, question.id)


async def approve_answer_key(
    db: AsyncSession,
    *,
    school_id: UUID,
    teacher: Teacher,
    answer_key_id: UUID,
    request_id: str,
) -> AnswerKeyResponse:
    ak = await db.scalar(
        select(AnswerKey).where(
            AnswerKey.school_id == school_id,
            AnswerKey.id == answer_key_id,
        )
    )
    if ak is None:
        raise AppError(404, "ANSWER_KEY_NOT_FOUND", "Answer key not found.")

    qv = await db.scalar(
        select(QuestionVersion).where(
            QuestionVersion.school_id == school_id,
            QuestionVersion.id == ak.question_version_id,
        )
    )
    if qv is None:
        raise AppError(404, "QUESTION_VERSION_NOT_FOUND", "Question version not found.")

    question = await db.scalar(
        select(Question).where(
            Question.school_id == school_id,
            Question.id == qv.question_id,
        )
    )
    if question is None:
        raise AppError(404, "QUESTION_NOT_FOUND", "Question not found.")

    await _verify_question_access(
        db, school_id=school_id, teacher=teacher, question=question
    )

    criteria_defs = [RubricCriterionDef.model_validate(c) for c in ak.criteria_json]
    try:
        validate_rubric_definition(criteria_defs, qv.max_marks, qv.mark_step)
    except ValueError as exc:
        raise AppError(422, "INVALID_RUBRIC", str(exc)) from exc

    now = datetime.now(timezone.utc)
    ak.is_approved = True
    ak.approved_by_teacher_id = teacher.id
    ak.approved_at = now

    # Pin this approved key onto any DRAFT exam_questions referencing this question_version;
    # NEVER mutate PUBLISHED/MARKING/CLOSED exam_questions (T05).
    draft_eqs = (
        await db.scalars(
            select(ExamQuestion)
            .join(
                ExamVersion,
                (ExamVersion.school_id == ExamQuestion.school_id)
                & (ExamVersion.id == ExamQuestion.exam_version_id),
            )
            .join(
                Exam,
                (Exam.school_id == ExamVersion.school_id)
                & (Exam.id == ExamVersion.exam_id),
            )
            .where(
                ExamQuestion.school_id == school_id,
                ExamQuestion.source_question_version_id == qv.id,
                Exam.state == ExamState.DRAFT,
            )
        )
    ).all()
    for eq in draft_eqs:
        eq.pinned_answer_key_id = ak.id
        eq.criteria_json = ak.criteria_json

    await write_audit_log(
        db,
        school_id=school_id,
        actor_type="TEACHER",
        actor_id=teacher.id,
        action="ANSWER_KEY_APPROVE",
        resource_type="answer_keys",
        resource_id=ak.id,
        revision=ak.key_version,
        request_id=request_id,
        metadata={"question_id": str(question.id), "question_version_id": str(qv.id)},
    )
    await db.commit()
    await db.refresh(ak)
    return _to_answer_key_response(ak, question.id)


async def publish_exam(
    db: AsyncSession,
    storage: StorageBackend,
    *,
    school_id: UUID,
    teacher: Teacher,
    exam_id: UUID,
    payload: ExamPublishRequest | None,
    if_match_header: str | None,
    request_id: str,
) -> ExamPublishResponse:
    exam = await _get_exam_with_access(
        db, school_id=school_id, teacher=teacher, exam_id=exam_id
    )
    verify_etag(exam.etag, if_match_header, payload.expected_etag if payload else None)

    if exam.state != ExamState.DRAFT:
        raise AppError(
            409,
            "EXAM_ALREADY_PUBLISHED",
            f"Exam cannot be published from state {exam.state.value}.",
        )

    draft_version = await db.scalar(
        select(ExamVersion).where(
            ExamVersion.school_id == school_id,
            ExamVersion.id == exam.current_version_id,
        )
    )
    if draft_version is None:
        raise AppError(409, "EXAM_VERSION_MISSING", "Draft exam version not found.")

    if payload and payload.choice_groups is not None:
        await _upsert_choice_groups(
            db,
            school_id=school_id,
            exam_version_id=draft_version.id,
            configs=payload.choice_groups,
        )

    exam_questions = list(
        (
            await db.scalars(
                select(ExamQuestion)
                .where(
                    ExamQuestion.school_id == school_id,
                    ExamQuestion.exam_version_id == draft_version.id,
                )
                .order_by(ExamQuestion.display_order.asc(), ExamQuestion.created_at.asc())
            )
        ).all()
    )
    if not exam_questions:
        raise AppError(422, "EXAM_HAS_NO_QUESTIONS", "Cannot publish an exam with zero questions.")

    # Unique label check
    seen_labels: set[str] = set()
    for eq in exam_questions:
        norm_lbl = eq.label.strip().lower()
        if not norm_lbl or norm_lbl in seen_labels:
            raise AppError(
                422,
                "DUPLICATE_QUESTION_LABELS",
                f"Duplicate or empty question label {eq.label!r} in exam.",
            )
        seen_labels.add(norm_lbl)

    # Approved answer key per question + rubric validation
    pinned_keys_by_eq: dict[UUID, AnswerKey] = {}
    for eq in exam_questions:
        if eq.source_question_version_id is None:
            raise AppError(
                422,
                "UNAPPROVED_ANSWER_KEY",
                f"Question {eq.label!r} has no source question version.",
            )
        approved_key = await db.scalar(
            select(AnswerKey)
            .where(
                AnswerKey.school_id == school_id,
                AnswerKey.question_version_id == eq.source_question_version_id,
                AnswerKey.is_approved.is_(True),
            )
            .order_by(AnswerKey.key_version.desc())
            .limit(1)
        )
        if approved_key is None:
            raise AppError(
                422,
                "UNAPPROVED_ANSWER_KEY",
                f"Question {eq.label!r} requires an approved answer key before publishing.",
            )
        criteria_defs = [RubricCriterionDef.model_validate(c) for c in approved_key.criteria_json]
        try:
            validate_rubric_definition(criteria_defs, eq.max_marks, eq.mark_step)
        except ValueError as exc:
            raise AppError(
                422,
                "INVALID_RUBRIC",
                f"Question {eq.label!r} rubric invalid: {exc}",
            ) from exc

        eq.pinned_answer_key_id = approved_key.id
        eq.criteria_json = approved_key.criteria_json
        pinned_keys_by_eq[eq.id] = approved_key

    # Validate choice groups and total_marks arithmetic
    choice_groups = list(
        (
            await db.scalars(
                select(ChoiceGroup)
                .where(
                    ChoiceGroup.school_id == school_id,
                    ChoiceGroup.exam_version_id == draft_version.id,
                )
                .order_by(ChoiceGroup.group_code.asc())
            )
        ).all()
    )
    cg_by_id = {cg.id: cg for cg in choice_groups}

    grouped_questions: dict[UUID, list[ExamQuestion]] = {cg.id: [] for cg in choice_groups}
    required_questions: list[ExamQuestion] = []

    for eq in exam_questions:
        if eq.choice_group_id is not None:
            if eq.choice_group_id not in grouped_questions:
                raise AppError(422, "INVALID_CHOICE_GROUP", "Question references unknown choice group.")
            grouped_questions[eq.choice_group_id].append(eq)
        else:
            if not eq.is_required:
                raise AppError(
                    422,
                    "INVALID_QUESTION_REQUIREMENT",
                    f"Ungrouped question {eq.label!r} must have is_required=True.",
                )
            required_questions.append(eq)

    computed_total = Decimal("0.00")
    for eq in required_questions:
        computed_total += Decimal(str(eq.max_marks))

    for cg in choice_groups:
        g_qs = grouped_questions[cg.id]
        if not g_qs:
            raise AppError(
                422,
                "EMPTY_CHOICE_GROUP",
                f"Choice group {cg.group_code!r} contains no questions.",
            )
        if cg.required_count < 1 or cg.required_count > len(g_qs):
            raise AppError(
                422,
                "INVALID_CHOICE_GROUP",
                f"Choice group {cg.group_code!r} required_count ({cg.required_count}) must be between 1 and {len(g_qs)}.",
            )
        for eq in g_qs:
            if eq.is_required:
                raise AppError(
                    422,
                    "INVALID_CHOICE_GROUP",
                    f"Question {eq.label!r} in choice group {cg.group_code!r} must have is_required=False.",
                )
        distinct_marks = {Decimal(str(eq.max_marks)).quantize(Decimal("0.01")) for eq in g_qs}
        if len(distinct_marks) != 1:
            raise AppError(
                422,
                "CHOICE_GROUP_UNEQUAL_MARKS",
                f"All questions in choice group {cg.group_code!r} must have identical max_marks.",
            )
        unit_marks = next(iter(distinct_marks))
        cg.total_options = len(g_qs)
        computed_total += Decimal(cg.required_count) * unit_marks

    computed_total = computed_total.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
    declared_total = Decimal(str(exam.total_marks)).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
    if declared_total <= Decimal("0") or computed_total != declared_total:
        raise AppError(
            422,
            "TOTAL_MARKS_MISMATCH",
            f"Computed exam total marks ({format_mark(computed_total)}) does not match declared exam.total_marks ({format_mark(declared_total)}).",
            details={
                "computed_total": format_mark(computed_total),
                "declared_total": format_mark(declared_total),
            },
        )

    # Freeze exam_roster from active enrolments in this class + term
    school_class = await db.scalar(
        select(SchoolClass).where(
            SchoolClass.school_id == school_id,
            SchoolClass.id == exam.class_id,
        )
    )
    if school_class is None:
        raise AppError(404, "CLASS_NOT_FOUND", "Class not found.")

    active_enrolments = list(
        (
            await db.scalars(
                select(Enrolment)
                .where(
                    Enrolment.school_id == school_id,
                    Enrolment.class_id == exam.class_id,
                    Enrolment.term == school_class.term,
                    Enrolment.status == "ACTIVE",
                )
                .order_by(Enrolment.roll_number.asc())
            )
        ).all()
    )
    for enrol in active_enrolments:
        db.add(
            ExamRoster(
                school_id=school_id,
                exam_version_id=draft_version.id,
                enrolment_id=enrol.id,
                student_id=enrol.student_id,
                roll_number=enrol.roll_number,
                attendance_status=AttendanceStatus.PRESENT,
            )
        )
    await db.flush()

    # Render & seal Student Paper PDF (zero answer keys) + Teacher Key Summary PDF
    paper_version = compute_paper_version(exam.id, draft_version.paper_revision)
    print_choice_groups = [
        StudentPrintChoiceGroup(
            group_code=cg.group_code,
            title=cg.title,
            required_count=cg.required_count,
            total_options=cg.total_options,
            selection_policy=cg.selection_policy,
        )
        for cg in choice_groups
    ]
    student_print_questions = [
        StudentPrintQuestion(
            exam_question_id=eq.id,
            label=eq.label,
            subpart=eq.subpart,
            prompt_text=eq.prompt_text,
            max_marks=Decimal(str(eq.max_marks)),
            is_required=eq.is_required,
            choice_group_code=(
                cg_by_id[eq.choice_group_id].group_code if eq.choice_group_id else None
            ),
        )
        for eq in exam_questions
    ]
    teacher_key_items = [
        TeacherKeyPrintItem(
            label=eq.label,
            subpart=eq.subpart,
            prompt_text=eq.prompt_text,
            max_marks=Decimal(str(eq.max_marks)),
            mark_step=Decimal(str(eq.mark_step)),
            is_required=eq.is_required,
            choice_group_code=(
                cg_by_id[eq.choice_group_id].group_code if eq.choice_group_id else None
            ),
            reference_text=pinned_keys_by_eq[eq.id].reference_text,
            criteria=pinned_keys_by_eq[eq.id].criteria_json,
        )
        for eq in exam_questions
    ]

    student_pdf_bytes, template_layout, student_page_count = render_student_paper_pdf(
        exam_title=exam.title,
        paper_version=paper_version,
        paper_revision=draft_version.paper_revision,
        capture_mode=exam.capture_mode,
        total_marks=declared_total,
        choice_groups=print_choice_groups,
        questions=student_print_questions,
    )
    teacher_pdf_bytes, teacher_page_count = render_teacher_key_pdf(
        exam_title=exam.title,
        paper_version=paper_version,
        paper_revision=draft_version.paper_revision,
        total_marks=declared_total,
        choice_groups=print_choice_groups,
        items=teacher_key_items,
    )

    student_media = await store_generated_pdf(
        db,
        storage,
        school_id=school_id,
        owner_teacher_id=teacher.id,
        pdf_bytes=student_pdf_bytes,
        page_count=student_page_count,
    )
    teacher_media = await store_generated_pdf(
        db,
        storage,
        school_id=school_id,
        owner_teacher_id=teacher.id,
        pdf_bytes=teacher_pdf_bytes,
        page_count=teacher_page_count,
    )

    now = datetime.now(timezone.utc)
    draft_version.capture_mode = exam.capture_mode
    draft_version.total_marks = declared_total
    draft_version.student_pdf_media_id = student_media.id
    draft_version.teacher_key_pdf_media_id = teacher_media.id
    draft_version.template_version = template_layout["template_version"]
    draft_version.template_layout_json = template_layout
    draft_version.published_by_teacher_id = teacher.id
    draft_version.published_at = now

    exam.state = ExamState.PUBLISHED
    exam.etag += 1
    exam.updated_at = now

    await write_audit_log(
        db,
        school_id=school_id,
        actor_type="TEACHER",
        actor_id=teacher.id,
        action="EXAM_PUBLISH",
        resource_type="exams",
        resource_id=exam.id,
        revision=draft_version.paper_revision,
        request_id=request_id,
        metadata={
            "exam_version_id": str(draft_version.id),
            "question_count": len(exam_questions),
            "roster_count": len(active_enrolments),
            "student_pdf_media_id": str(student_media.id),
            "teacher_key_pdf_media_id": str(teacher_media.id),
        },
    )
    await db.commit()
    await db.refresh(exam)
    await db.refresh(draft_version)

    q_responses = [
        _to_exam_question_response(
            eq,
            choice_group_code=(
                cg_by_id[eq.choice_group_id].group_code if eq.choice_group_id else None
            ),
            latest_answer_key=(
                _to_answer_key_response(pinned_keys_by_eq[eq.id], eq.source_question_id)
                if eq.source_question_id is not None
                else None
            ),
        )
        for eq in exam_questions
    ]

    return ExamPublishResponse(
        exam=_to_exam_response(exam),
        exam_version=_to_exam_version_response(draft_version),
        choice_groups=[_to_choice_group_response(cg) for cg in choice_groups],
        questions=q_responses,
        roster_count=len(active_enrolments),
        student_pdf_media_id=student_media.id,
        teacher_key_pdf_media_id=teacher_media.id,
    )


async def get_exam_print_output(
    db: AsyncSession,
    storage: StorageBackend,
    *,
    school_id: UUID,
    teacher: Teacher,
    exam_id: UUID,
    variant: Literal["student", "teacher_key"],
    output_format: Literal["pdf", "json"],
) -> tuple[int, PrintLayoutJsonResponse | tuple[bytes, str]]:
    exam = await _get_exam_with_access(
        db, school_id=school_id, teacher=teacher, exam_id=exam_id
    )
    if exam.state == ExamState.DRAFT or exam.current_version_id is None:
        raise AppError(
            409,
            "EXAM_NOT_PUBLISHED",
            "Exam must be published before printing papers or templates.",
        )

    version = await db.scalar(
        select(ExamVersion).where(
            ExamVersion.school_id == school_id,
            ExamVersion.id == exam.current_version_id,
        )
    )
    if version is None or version.published_at is None:
        raise AppError(409, "EXAM_NOT_PUBLISHED", "Published exam version not found.")

    paper_version = compute_paper_version(exam.id, version.paper_revision)

    if output_format == "json":
        teacher_keys: list[dict[str, Any]] | None = None
        if variant == "teacher_key":
            eqs = list(
                (
                    await db.scalars(
                        select(ExamQuestion)
                        .where(
                            ExamQuestion.school_id == school_id,
                            ExamQuestion.exam_version_id == version.id,
                        )
                        .order_by(ExamQuestion.display_order.asc())
                    )
                ).all()
            )
            teacher_keys = []
            for eq in eqs:
                ref_text = ""
                if eq.pinned_answer_key_id is not None:
                    ak = await db.scalar(
                        select(AnswerKey).where(
                            AnswerKey.school_id == school_id,
                            AnswerKey.id == eq.pinned_answer_key_id,
                        )
                    )
                    if ak is not None:
                        ref_text = ak.reference_text
                teacher_keys.append(
                    {
                        "exam_question_id": str(eq.id),
                        "label": eq.label,
                        "max_marks": format_mark(Decimal(str(eq.max_marks))),
                        "mark_step": format_mark(Decimal(str(eq.mark_step))),
                        "reference_text": ref_text,
                        "criteria": eq.criteria_json or [],
                    }
                )

        return exam.etag, PrintLayoutJsonResponse(
            exam_id=exam.id,
            exam_version_id=version.id,
            paper_revision=version.paper_revision,
            paper_version=paper_version,
            template_version=version.template_version,
            variant=variant,
            capture_mode=version.capture_mode,
            student_pdf_media_id=version.student_pdf_media_id,
            teacher_key_pdf_media_id=version.teacher_key_pdf_media_id,
            template_layout=version.template_layout_json or {},
            teacher_keys=teacher_keys,
        )

    media_id = (
        version.student_pdf_media_id
        if variant == "student"
        else version.teacher_key_pdf_media_id
    )
    if media_id is None:
        raise AppError(404, "PRINT_TEMPLATE_NOT_FOUND", "Printable PDF has not been generated.")

    media = await db.scalar(
        select(MediaObject).where(
            MediaObject.school_id == school_id,
            MediaObject.id == media_id,
        )
    )
    if media is None or media.lifecycle_state != MediaLifecycleState.READY or not media.final_key:
        raise AppError(404, "PRINT_TEMPLATE_NOT_FOUND", "Printable PDF media is unavailable.")

    pdf_bytes = storage.get_bytes(media.final_key)
    filename = f"{paper_version}_{variant}.pdf"
    return exam.etag, (pdf_bytes, filename)
