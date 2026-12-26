"""Milestone 6 Question Bank service: multi-file ingestion, extraction, Groq/worker analysis, save, exam import, and AI key drafting."""

from __future__ import annotations

import logging
from datetime import datetime, timezone
from decimal import Decimal, ROUND_HALF_UP
from typing import Any
from uuid import UUID, uuid4

from sqlalchemy import and_, func, or_, select
from sqlalchemy.ext.asyncio import AsyncSession

from backend.app.config import Settings, get_settings
from backend.app.core.errors import AppError
from backend.app.db.models import (
    AIJob,
    AnswerKey,
    BankFile,
    ChoiceGroup,
    Exam,
    ExamQuestion,
    ExamVersion,
    MediaObject,
    Question,
    QuestionBank,
    QuestionVersion,
    School,
    Subject,
    Teacher,
    TeacherClass,
)
from backend.app.schemas.common import CursorPage, decode_cursor, encode_cursor
from backend.app.schemas.exams import AnswerKeyResponse, ExamQuestionResponse
from backend.app.schemas.qbank import (
    BankFileResponse,
    BankQuestionItemResponse,
    ExamImportQuestionsRequest,
    ExamImportQuestionsResponse,
    GenerateKeyResponse,
    QuestionBankAnalyzeResponse,
    QuestionBankCreateRequest,
    QuestionBankDetailResponse,
    QuestionBankSaveRequest,
    QuestionBankSaveResponse,
    QuestionBankSummaryResponse,
)
from backend.app.services.audit_service import write_audit_log
from backend.app.services.auth_service import verify_class_access
from backend.app.services.exam_service import _to_answer_key_response, _to_exam_question_response, _verify_question_access
from backend.app.services.job_service import (
    enqueue_job,
    register_job_fail_handler,
    register_job_result_handler,
)
from backend.app.services.storage_service import StorageBackend, get_storage_backend
from shared.grading_validator import assert_no_forbidden_grading_fields, validate_rubric_definition
from shared.schemas import (
    AnswerKeySource,
    BankAnalyzeResultPayload,
    ExamState,
    KeyDraftResultPayload,
    MediaLifecycleState,
    OcrResultPayload,
    PdfExtractResultPayload,
    RubricCriterionDef,
    TargetQueue,
    TaskKind,
    UserRole,
    format_mark,
    parse_decimal_mark,
)

logger = logging.getLogger(__name__)


def _parse_uuid(value: Any) -> UUID | None:
    if value is None:
        return None
    if isinstance(value, UUID):
        return value
    try:
        return UUID(str(value))
    except (ValueError, TypeError):
        return None


def _to_bank_file_response(bf: BankFile) -> BankFileResponse:
    return BankFileResponse(
        id=bf.id,
        school_id=bf.school_id,
        question_bank_id=bf.question_bank_id,
        media_id=bf.media_id,
        file_order=bf.file_order,
        source_type=bf.source_type,
        extraction_status=bf.extraction_status,
        page_count=bf.page_count,
        warnings=list(bf.warnings_json or []),
        created_at=bf.created_at,
    )


async def _load_bank_question_items(
    db: AsyncSession,
    *,
    school_id: UUID,
    bank_id: UUID,
) -> list[BankQuestionItemResponse]:
    questions = list(
        (
            await db.scalars(
                select(Question)
                .where(
                    Question.school_id == school_id,
                    Question.question_bank_id == bank_id,
                )
                .order_by(Question.created_at.asc(), Question.id.asc())
            )
        ).all()
    )
    items: list[BankQuestionItemResponse] = []
    for q in questions:
        if q.current_version_id is None:
            continue
        qv = await db.scalar(
            select(QuestionVersion).where(
                QuestionVersion.school_id == school_id,
                QuestionVersion.id == q.current_version_id,
            )
        )
        if qv is None:
            continue
        latest_key = await db.scalar(
            select(AnswerKey)
            .where(
                AnswerKey.school_id == school_id,
                AnswerKey.question_version_id == qv.id,
            )
            .order_by(AnswerKey.key_version.desc())
            .limit(1)
        )
        items.append(
            BankQuestionItemResponse(
                question_id=q.id,
                question_version_id=qv.id,
                version_num=qv.version_num,
                label=qv.label,
                prompt_text=qv.prompt_text,
                question_type=qv.question_type,
                topic=qv.topic,
                difficulty=qv.difficulty,
                bloom_level=qv.bloom_level,
                max_marks=qv.max_marks,
                mark_step=qv.mark_step,
                media_id=qv.media_id,
                source_page_ref=qv.source_page_ref,
                source_bbox=qv.source_bbox_json,
                status=qv.status,
                is_bank_approved=qv.is_bank_approved,
                latest_answer_key_id=latest_key.id if latest_key else None,
                latest_answer_key_approved=latest_key.is_approved if latest_key else None,
                created_at=qv.created_at,
            )
        )
    return items


async def list_question_banks(
    db: AsyncSession,
    *,
    school_id: UUID,
    teacher: Teacher,
    subject_id: UUID | None = None,
    is_saved: bool | None = None,
    status: str | None = None,
    cursor: str | None = None,
    limit: int = 50,
) -> CursorPage[QuestionBankSummaryResponse]:
    stmt = select(QuestionBank).where(QuestionBank.school_id == school_id)
    if teacher.role != UserRole.SCHOOL_ADMIN:
        stmt = stmt.where(QuestionBank.owner_teacher_id == teacher.id)
    if subject_id is not None:
        stmt = stmt.where(QuestionBank.subject_id == subject_id)
    if is_saved is not None:
        stmt = stmt.where(QuestionBank.is_saved.is_(is_saved))
    if status is not None and status.strip():
        stmt = stmt.where(QuestionBank.status == status.strip().upper())

    if cursor:
        ts, bid = decode_cursor(cursor)
        stmt = stmt.where(
            or_(
                QuestionBank.created_at < ts,
                and_(QuestionBank.created_at == ts, QuestionBank.id < bid),
            )
        )
    stmt = stmt.order_by(QuestionBank.created_at.desc(), QuestionBank.id.desc()).limit(limit + 1)
    rows = list((await db.scalars(stmt)).all())
    has_more = len(rows) > limit
    page = rows[:limit]
    next_cursor = (
        encode_cursor(page[-1].created_at, page[-1].id)
        if has_more and page
        else None
    )

    bank_ids = [b.id for b in page]
    file_counts: dict[UUID, int] = {}
    q_counts: dict[UUID, int] = {}
    if bank_ids:
        bf_rows = (
            await db.execute(
                select(BankFile.question_bank_id, func.count(BankFile.id))
                .where(
                    BankFile.school_id == school_id,
                    BankFile.question_bank_id.in_(bank_ids),
                )
                .group_by(BankFile.question_bank_id)
            )
        ).all()
        file_counts = {bid: int(cnt) for bid, cnt in bf_rows}

        q_rows = (
            await db.execute(
                select(Question.question_bank_id, func.count(Question.id))
                .where(
                    Question.school_id == school_id,
                    Question.question_bank_id.in_(bank_ids),
                )
                .group_by(Question.question_bank_id)
            )
        ).all()
        q_counts = {bid: int(cnt) for bid, cnt in q_rows if bid is not None}

    items = [
        QuestionBankSummaryResponse(
            id=b.id,
            school_id=b.school_id,
            owner_teacher_id=b.owner_teacher_id,
            subject_id=b.subject_id,
            title=b.title,
            status=b.status,
            is_saved=b.is_saved,
            question_count=q_counts.get(b.id, 0),
            file_count=file_counts.get(b.id, 0),
            created_at=b.created_at,
            updated_at=b.updated_at,
        )
        for b in page
    ]
    return CursorPage(items=items, next_cursor=next_cursor)


async def _get_bank_with_access(
    db: AsyncSession,
    *,
    school_id: UUID,
    teacher: Teacher,
    bank_id: UUID,
) -> QuestionBank:
    bank = await db.scalar(
        select(QuestionBank).where(
            QuestionBank.school_id == school_id,
            QuestionBank.id == bank_id,
        )
    )
    if bank is None:
        raise AppError(404, "QUESTION_BANK_NOT_FOUND", "Question bank not found.")
    if bank.owner_teacher_id != teacher.id and teacher.role != UserRole.SCHOOL_ADMIN:
        raise AppError(403, "QUESTION_BANK_ACCESS_DENIED", "You do not have access to this question bank.")
    return bank


async def _build_bank_detail(
    db: AsyncSession,
    bank: QuestionBank,
) -> QuestionBankDetailResponse:
    files = list(
        (
            await db.scalars(
                select(BankFile)
                .where(
                    BankFile.school_id == bank.school_id,
                    BankFile.question_bank_id == bank.id,
                )
                .order_by(BankFile.file_order.asc())
            )
        ).all()
    )
    questions = await _load_bank_question_items(
        db, school_id=bank.school_id, bank_id=bank.id
    )
    return QuestionBankDetailResponse(
        id=bank.id,
        school_id=bank.school_id,
        owner_teacher_id=bank.owner_teacher_id,
        subject_id=bank.subject_id,
        title=bank.title,
        status=bank.status,
        is_saved=bank.is_saved,
        analysis_summary=bank.analysis_summary_json,
        files=[_to_bank_file_response(f) for f in files],
        questions=questions,
        created_at=bank.created_at,
        updated_at=bank.updated_at,
    )


async def create_question_bank(
    db: AsyncSession,
    *,
    school_id: UUID,
    teacher: Teacher,
    payload: QuestionBankCreateRequest,
    request_id: str,
) -> QuestionBankDetailResponse:
    subject = await db.scalar(
        select(Subject).where(
            Subject.school_id == school_id,
            Subject.id == payload.subject_id,
        )
    )
    if subject is None:
        raise AppError(404, "SUBJECT_NOT_FOUND", "Subject not found.")

    if teacher.role != UserRole.SCHOOL_ADMIN:
        has_class = await db.scalar(
            select(TeacherClass.id)
            .where(
                TeacherClass.school_id == school_id,
                TeacherClass.teacher_id == teacher.id,
            )
            .limit(1)
        )
        if has_class is None:
            raise AppError(403, "FORBIDDEN", "Teacher must be assigned to a class to create a question bank.")

    if payload.source_types is not None and len(payload.source_types) != len(payload.media_ids):
        raise AppError(
            422,
            "SOURCE_TYPES_MISMATCH",
            "source_types length must match media_ids length.",
        )

    media_objs: list[MediaObject] = []
    for mid in payload.media_ids:
        media = await db.scalar(
            select(MediaObject).where(
                MediaObject.school_id == school_id,
                MediaObject.id == mid,
            )
        )
        if media is None:
            raise AppError(404, "MEDIA_NOT_FOUND", f"Media {mid} not found.")
        if media.owner_teacher_id != teacher.id and teacher.role != UserRole.SCHOOL_ADMIN:
            raise AppError(403, "MEDIA_ACCESS_DENIED", "You do not own this media file.")
        if media.lifecycle_state != MediaLifecycleState.READY:
            raise AppError(
                409,
                "MEDIA_NOT_READY",
                f"Media {mid} is in state {media.lifecycle_state.value}; must be READY.",
            )
        media_objs.append(media)

    bank = QuestionBank(
        school_id=school_id,
        owner_teacher_id=teacher.id,
        subject_id=payload.subject_id,
        title=payload.title.strip(),
        status="UPLOADED",
        analysis_summary_json={"extracted_texts": [], "analysis_round": 0},
        is_saved=False,
    )
    db.add(bank)
    await db.flush()

    for idx, media in enumerate(media_objs, start=1):
        if payload.source_types is not None:
            src_type = payload.source_types[idx - 1]
        elif media.mime_type == "application/pdf":
            src_type = "DIGITAL_PDF"
        elif media.mime_type in ("image/jpeg", "image/png"):
            src_type = "SCAN_IMAGE"
        else:
            raise AppError(
                422,
                "UNSUPPORTED_MEDIA_TYPE",
                f"Unsupported media mime_type {media.mime_type} for question bank.",
            )

        db.add(
            BankFile(
                school_id=school_id,
                question_bank_id=bank.id,
                media_id=media.id,
                file_order=idx,
                source_type=src_type,
                extraction_status="PENDING",
                page_count=media.page_count,
                warnings_json=[],
            )
        )

    if payload.prompts:
        await _materialize_bank_questions(
            db, bank=bank,
            raw_questions=[{"prompt_text": prompt} for prompt in payload.prompts],
            summary={"source": "teacher", "question_count": len(payload.prompts)},
            duplicate_warnings=[],
        )

    await write_audit_log(
        db,
        school_id=school_id,
        actor_type="TEACHER",
        actor_id=teacher.id,
        action="QUESTION_BANK_CREATE",
        resource_type="question_banks",
        resource_id=bank.id,
        request_id=request_id,
        metadata={"file_count": len(media_objs), "prompt_count": len(payload.prompts),
                  "subject_id": str(payload.subject_id)},
    )
    await db.commit()
    await db.refresh(bank)
    return await _build_bank_detail(db, bank)


async def _materialize_bank_questions(
    session: AsyncSession,
    *,
    bank: QuestionBank,
    raw_questions: list[dict[str, Any]],
    summary: dict[str, Any],
    duplicate_warnings: list[str],
) -> list[Question]:
    """Create Question & QuestionVersion rows from analyzed question items."""
    existing_prompts = set(
        (
            await session.scalars(
                select(QuestionVersion.prompt_text)
                .join(
                    Question,
                    (Question.school_id == QuestionVersion.school_id)
                    & (Question.id == QuestionVersion.question_id),
                )
                .where(
                    Question.school_id == bank.school_id,
                    Question.question_bank_id == bank.id,
                )
            )
        ).all()
    )
    existing_count = int(
        (
            await session.scalar(
                select(func.count())
                .select_from(Question)
                .where(
                    Question.school_id == bank.school_id,
                    Question.question_bank_id == bank.id,
                )
            )
        )
        or 0
    )

    created: list[Question] = []
    next_idx = existing_count + 1
    for item in raw_questions:
        prompt_text = str(item.get("prompt_text") or item.get("text") or "").strip()
        if not prompt_text:
            continue
        if prompt_text in existing_prompts:
            continue
        existing_prompts.add(prompt_text)

        label = str(item.get("label") or f"Q{next_idx}").strip()[:64]
        q_type = str(item.get("question_type") or "SHORT_ANSWER").strip()[:64]
        topic = str(item["topic"]).strip()[:128] if item.get("topic") else None
        difficulty = str(item["difficulty"]).strip()[:64] if item.get("difficulty") else None
        bloom_level = str(item["bloom_level"]).strip()[:64] if item.get("bloom_level") else None
        source_page_ref = (
            str(item["source_page_ref"]).strip()[:128]
            if item.get("source_page_ref") is not None
            else (f"page:{item['page_num']}" if item.get("page_num") is not None else None)
        )
        source_bbox = item.get("source_bbox") if isinstance(item.get("source_bbox"), dict) else None

        try:
            max_marks = parse_decimal_mark(item.get("max_marks", "2.00"))
            if max_marks <= Decimal("0"):
                max_marks = Decimal("2.00")
        except ValueError:
            max_marks = Decimal("2.00")

        try:
            mark_step = parse_decimal_mark(item.get("mark_step", "0.50"))
            if mark_step <= Decimal("0") or (max_marks % mark_step) != Decimal("0"):
                mark_step = Decimal("0.50")
                if (max_marks % mark_step) != Decimal("0"):
                    mark_step = max_marks
        except ValueError:
            mark_step = Decimal("0.50")

        q = Question(
            school_id=bank.school_id,
            owner_teacher_id=bank.owner_teacher_id,
            question_bank_id=bank.id,
        )
        session.add(q)
        await session.flush()

        qv = QuestionVersion(
            school_id=bank.school_id,
            question_id=q.id,
            version_num=1,
            label=label,
            prompt_text=prompt_text,
            question_type=q_type,
            topic=topic,
            difficulty=difficulty,
            bloom_level=bloom_level,
            max_marks=max_marks,
            mark_step=mark_step,
            source_page_ref=source_page_ref,
            source_bbox_json=source_bbox,
            status="REVIEW",
            is_bank_approved=False,
            created_by_teacher_id=bank.owner_teacher_id,
        )
        session.add(qv)
        await session.flush()
        q.current_version_id = qv.id
        created.append(q)
        next_idx += 1

    prev_summary = dict(bank.analysis_summary_json or {})
    prev_summary.update(
        {
            "summary": summary,
            "duplicate_warnings": duplicate_warnings,
            "question_count": existing_count + len(created),
        }
    )
    bank.analysis_summary_json = prev_summary
    bank.status = "REVIEW"
    bank.updated_at = datetime.now(timezone.utc)
    return created


async def _collect_forbidden_values(
    session: AsyncSession,
    *,
    school_id: UUID,
    teacher_id: UUID | None = None,
) -> list[str]:
    values: list[str] = []
    school = await session.scalar(select(School).where(School.id == school_id))
    if school and school.name:
        values.append(school.name)
    if teacher_id is not None:
        teacher = await session.scalar(
            select(Teacher).where(Teacher.school_id == school_id, Teacher.id == teacher_id)
        )
        if teacher and teacher.full_name:
            values.append(teacher.full_name)
    return values


async def _try_groq_analyze_bank(
    session: AsyncSession,
    *,
    bank: QuestionBank,
    extracted_pages: list[dict[str, Any]],
    settings: Settings,
) -> dict[str, Any] | None:
    if not settings.cloud_configured:
        return None
    try:
        from backend.app.services.groq_client import GroqClient
    except ImportError:
        return None

    forbidden = await _collect_forbidden_values(
        session, school_id=bank.school_id, teacher_id=bank.owner_teacher_id
    )
    try:
        client = GroqClient(settings)
        res = await client.analyze_question_bank(
            title=bank.title,
            extracted_pages=[{"file_order": page["file_order"], "text": page["text"]}
                             for page in extracted_pages],
            forbidden_values=forbidden,
        )
        if res is not None:
            assert_no_forbidden_grading_fields(res)
        return res
    except Exception as exc:
        logger.warning("Cloud AI analyze_question_bank failed, falling back to worker queue: %s", exc)
        return None


async def _finalize_or_enqueue_bank_analysis(
    session: AsyncSession,
    bank: QuestionBank,
    *,
    settings: Settings | None = None,
) -> AIJob | None:
    cfg = settings or session.info.get("settings") or get_settings()
    summary_data = dict(bank.analysis_summary_json or {})
    extracted = list(summary_data.get("extracted_texts") or [])
    extracted.sort(key=lambda item: int(item.get("file_order", 0)))

    use_cloud = bool(summary_data.get("use_cloud_ai", True)) and cfg.cloud_configured
    if use_cloud:
        groq_out = await _try_groq_analyze_bank(
            session, bank=bank, extracted_pages=extracted, settings=cfg
        )
        candidates = (groq_out or {}).get("questions", [])
        labelled_count = sum(len(page.get("extracted_questions", [])) for page in extracted)
        # Keep every labelled question if cloud output is incomplete or unusable.
        if (isinstance(candidates, list) and candidates and len(candidates) >= labelled_count
                and all(isinstance(q, dict) and str(q.get("prompt_text") or "").strip() for q in candidates)
                and len({str(q["prompt_text"]).strip() for q in candidates}) == len(candidates)):
            await _materialize_bank_questions(
                session,
                bank=bank,
                raw_questions=list(groq_out.get("questions") or []),
                summary=dict(groq_out.get("summary") or {"source": cfg.CLOUD_AI_PROVIDER + "_cloud"}),
                duplicate_warnings=[str(w) for w in (groq_out.get("duplicate_warnings") or [])],
            )
            return None

    if cfg.LOCAL_BANK_PDF and extracted and all(f.get("source_type") == "DIGITAL_PDF" for f in extracted):
        questions = [q for file in extracted for q in file["extracted_questions"]]
        if (any(not file["extracted_questions"] for file in extracted)
                or any(not q["prompt_text"] for q in questions)):
            raise AppError(422, "QUESTION_LABELS_REQUIRED",
                           "Number each question Q1, Q2 and so on, or use Type or paste.")
        prompts = [q["prompt_text"] for q in questions]
        if len(prompts) != len(set(prompts)):
            raise AppError(422, "DUPLICATE_BANK_QUESTIONS",
                           "Repeated question text found. Review your files before importing.")
        if len(questions) > 100:
            raise AppError(422, "BANK_TOO_LARGE", "Split this document into sets of at most 100 questions.")
        await _materialize_bank_questions(
            session, bank=bank, raw_questions=questions,
            summary={"source": "pdf_text", "question_count": len(questions)},
            duplicate_warnings=["Check question text and marks against your original PDF before saving."],
        )
        return None

    analysis_round = int(summary_data.get("analysis_round", 1))
    job = await enqueue_job(
        session,
        school_id=bank.school_id,
        kind=TaskKind.ANALYZE_QUESTION_BANK,
        target_queue=TargetQueue.KAGGLE_GPU,
        idempotency_key=f"qbank_analyze:{bank.id}:r{analysis_round}",
        target_entity_type="question_banks",
        target_entity_id=bank.id,
        target_revision=analysis_round,
        payload={
            "bank_id": str(bank.id),
            "subject_id": str(bank.subject_id),
            "title": bank.title,
            "extracted_texts": extracted,
        },
        priority=5,
    )
    return job


async def analyze_question_bank(
    db: AsyncSession,
    *,
    school_id: UUID,
    teacher: Teacher,
    bank_id: UUID,
    use_cloud_ai: bool,
    settings: Settings,
    request_id: str,
) -> QuestionBankAnalyzeResponse:
    bank = await _get_bank_with_access(
        db, school_id=school_id, teacher=teacher, bank_id=bank_id
    )
    await db.refresh(bank, with_for_update=True)
    if bank.status not in ("UPLOADED", "FAILED"):
        raise AppError(409, "BANK_ALREADY_ANALYZED", "Open the existing bank to review its progress.")
    files = list(
        (
            await db.scalars(
                select(BankFile)
                .where(
                    BankFile.school_id == school_id,
                    BankFile.question_bank_id == bank.id,
                )
                .order_by(BankFile.file_order.asc())
            )
        ).all()
    )
    if not files:
        raise AppError(422, "EMPTY_QUESTION_BANK", "Question bank has no attached files.")

    prev_summary = dict(bank.analysis_summary_json or {})
    analysis_round = int(prev_summary.get("analysis_round", 0)) + 1
    prev_summary["analysis_round"] = analysis_round
    prev_summary["use_cloud_ai"] = use_cloud_ai
    prev_summary.setdefault("extracted_texts", [])
    bank.analysis_summary_json = prev_summary
    bank.status = "PROCESSING"
    bank.updated_at = datetime.now(timezone.utc)

    if settings.LOCAL_BANK_PDF and all(file.source_type == "DIGITAL_PDF" for file in files):
        from backend.app.services.bank_pdf import extract_bank_file
        storage = get_storage_backend(settings)
        extracted = [await extract_bank_file(db, storage, bank, file) for file in files]
        bank.analysis_summary_json = {**prev_summary, "extracted_texts": extracted}

    job_ids: list[UUID] = []
    pending_extraction = False
    for bf in files:
        if bf.extraction_status == "EXTRACTED":
            continue
        pending_extraction = True
        if bf.source_type == "DIGITAL_PDF":
            job = await enqueue_job(
                db,
                school_id=school_id,
                kind=TaskKind.EXTRACT_PDF_TEXT,
                target_queue=TargetQueue.CPU_LOCAL,
                idempotency_key=f"qbank_extract:{bank.id}:r{analysis_round}:{bf.id}",
                target_entity_type="question_banks",
                target_entity_id=bank.id,
                target_revision=analysis_round,
                payload={
                    "bank_id": str(bank.id),
                    "bank_file_id": str(bf.id),
                    "file_order": bf.file_order,
                    "source_media_id": str(bf.media_id),
                    "media_id": str(bf.media_id),
                },
                priority=6,
            )
            job_ids.append(job.id)
        else:
            job = await enqueue_job(
                db,
                school_id=school_id,
                kind=TaskKind.OCR_PRINTED_SCAN,
                target_queue=TargetQueue.KAGGLE_GPU,
                idempotency_key=f"qbank_ocr:{bank.id}:r{analysis_round}:{bf.id}",
                target_entity_type="question_banks",
                target_entity_id=bank.id,
                target_revision=analysis_round,
                payload={
                    "bank_id": str(bank.id),
                    "bank_file_id": str(bf.id),
                    "file_order": bf.file_order,
                    "source_media_id": str(bf.media_id),
                    "media_id": str(bf.media_id),
                },
                priority=6,
            )
            job_ids.append(job.id)

    if not pending_extraction:
        analyze_job = await _finalize_or_enqueue_bank_analysis(
            db, bank, settings=settings
        )
        if analyze_job is not None:
            job_ids.append(analyze_job.id)

    await write_audit_log(
        db,
        school_id=school_id,
        actor_type="TEACHER",
        actor_id=teacher.id,
        action="QUESTION_BANK_ANALYZE",
        resource_type="question_banks",
        resource_id=bank.id,
        revision=analysis_round,
        request_id=request_id,
        metadata={"job_count": len(job_ids), "use_cloud_ai": use_cloud_ai},
    )
    await db.commit()
    await db.refresh(bank)

    questions = await _load_bank_question_items(db, school_id=school_id, bank_id=bank.id)
    summary_dict = dict(bank.analysis_summary_json or {})
    return QuestionBankAnalyzeResponse(
        bank_id=bank.id,
        status=bank.status,
        job_ids=job_ids,
        summary=dict(summary_dict.get("summary") or {}),
        duplicate_warnings=[str(w) for w in (summary_dict.get("duplicate_warnings") or [])],
        questions=questions,
    )


async def get_question_bank_detail(
    db: AsyncSession,
    *,
    school_id: UUID,
    teacher: Teacher,
    bank_id: UUID,
) -> QuestionBankDetailResponse:
    bank = await _get_bank_with_access(
        db, school_id=school_id, teacher=teacher, bank_id=bank_id
    )
    return await _build_bank_detail(db, bank)


async def save_question_bank(
    db: AsyncSession,
    *,
    school_id: UUID,
    teacher: Teacher,
    bank_id: UUID,
    payload: QuestionBankSaveRequest,
    request_id: str,
) -> QuestionBankSaveResponse:
    bank = await _get_bank_with_access(
        db, school_id=school_id, teacher=teacher, bank_id=bank_id
    )
    if payload.title is not None:
        bank.title = payload.title.strip()

    bank_questions = list(
        (
            await db.scalars(
                select(Question)
                .where(
                    Question.school_id == school_id,
                    Question.question_bank_id == bank.id,
                )
                .order_by(Question.created_at.asc())
            )
        ).all()
    )
    q_by_id = {q.id: q for q in bank_questions}
    explicitly_handled: set[UUID] = set()

    for item in payload.questions or []:
        q = q_by_id.get(item.question_id)
        if q is None or q.current_version_id is None:
            raise AppError(
                404,
                "QUESTION_NOT_FOUND",
                f"Question {item.question_id} does not belong to this question bank.",
            )
        explicitly_handled.add(q.id)
        cur_qv = await db.scalar(
            select(QuestionVersion).where(
                QuestionVersion.school_id == school_id,
                QuestionVersion.id == q.current_version_id,
            )
        )
        if cur_qv is None:
            continue

        new_label = item.label.strip() if item.label is not None else cur_qv.label
        new_prompt = item.prompt_text.strip() if item.prompt_text is not None else cur_qv.prompt_text
        new_type = item.question_type.strip() if item.question_type is not None else cur_qv.question_type
        new_topic = item.topic.strip() if item.topic is not None else cur_qv.topic
        new_diff = item.difficulty.strip() if item.difficulty is not None else cur_qv.difficulty
        new_bloom = item.bloom_level.strip() if item.bloom_level is not None else cur_qv.bloom_level
        new_max = item.max_marks if item.max_marks is not None else cur_qv.max_marks
        new_step = item.mark_step if item.mark_step is not None else cur_qv.mark_step

        if new_max <= Decimal("0") or new_step <= Decimal("0") or (new_max % new_step) != Decimal("0"):
            raise AppError(
                422,
                "INVALID_MARKS",
                f"Question {new_label!r} max_marks must be positive and divisible by mark_step.",
            )

        changed = (
            new_label != cur_qv.label
            or new_prompt != cur_qv.prompt_text
            or new_type != cur_qv.question_type
            or new_topic != cur_qv.topic
            or new_diff != cur_qv.difficulty
            or new_bloom != cur_qv.bloom_level
            or new_max != cur_qv.max_marks
            or new_step != cur_qv.mark_step
        )
        if changed:
            max_ver = await db.scalar(
                select(func.max(QuestionVersion.version_num)).where(
                    QuestionVersion.school_id == school_id,
                    QuestionVersion.question_id == q.id,
                )
            )
            new_qv = QuestionVersion(
                school_id=school_id,
                question_id=q.id,
                version_num=int(max_ver or 0) + 1,
                label=new_label,
                prompt_text=new_prompt,
                question_type=new_type,
                topic=new_topic,
                difficulty=new_diff,
                bloom_level=new_bloom,
                max_marks=new_max,
                mark_step=new_step,
                media_id=cur_qv.media_id,
                source_page_ref=cur_qv.source_page_ref,
                source_bbox_json=cur_qv.source_bbox_json,
                status="APPROVED" if item.approve else "REVIEW",
                is_bank_approved=item.approve,
                created_by_teacher_id=teacher.id,
            )
            db.add(new_qv)
            await session_flush(db)
            q.current_version_id = new_qv.id
        else:
            cur_qv.is_bank_approved = item.approve
            cur_qv.status = "APPROVED" if item.approve else "REVIEW"

    if payload.approve_all:
        for q in bank_questions:
            if q.id in explicitly_handled or q.current_version_id is None:
                continue
            cur_qv = await db.scalar(
                select(QuestionVersion).where(
                    QuestionVersion.school_id == school_id,
                    QuestionVersion.id == q.current_version_id,
                )
            )
            if cur_qv is not None:
                cur_qv.is_bank_approved = True
                cur_qv.status = "APPROVED"

    bank.is_saved = True
    bank.status = "SAVED"
    bank.updated_at = datetime.now(timezone.utc)

    await write_audit_log(
        db,
        school_id=school_id,
        actor_type="TEACHER",
        actor_id=teacher.id,
        action="QUESTION_BANK_SAVE",
        resource_type="question_banks",
        resource_id=bank.id,
        request_id=request_id,
        metadata={"question_count": len(bank_questions)},
    )
    await db.commit()

    items = await _load_bank_question_items(db, school_id=school_id, bank_id=bank.id)
    approved_count = sum(1 for item in items if item.is_bank_approved)
    return QuestionBankSaveResponse(
        bank_id=bank.id,
        status=bank.status,
        is_saved=bank.is_saved,
        saved_question_count=approved_count,
        questions=items,
    )


async def session_flush(db: AsyncSession) -> None:
    await db.flush()


async def import_questions_to_exam(
    db: AsyncSession,
    *,
    school_id: UUID,
    teacher: Teacher,
    exam_id: UUID,
    payload: ExamImportQuestionsRequest,
    request_id: str,
) -> tuple[int, ExamImportQuestionsResponse]:
    exam = await db.scalar(
        select(Exam).where(
            Exam.school_id == school_id,
            Exam.id == exam_id,
        ).with_for_update()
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

    if exam.state != ExamState.DRAFT:
        raise AppError(
            409,
            "EXAM_NOT_DRAFT",
            f"Cannot import questions into exam in state {exam.state.value}.",
        )

    draft_version = await db.scalar(
        select(ExamVersion).where(
            ExamVersion.school_id == school_id,
            ExamVersion.id == exam.current_version_id,
        )
    )
    if draft_version is None:
        raise AppError(409, "EXAM_VERSION_MISSING", "Draft exam version not found.")

    if len(set(payload.question_version_ids)) != len(payload.question_version_ids):
        raise AppError(422, "DUPLICATE_QUESTION", "Select each question once.")

    banks: dict[UUID, QuestionBank] = {}
    qvs = list(
        (
            await db.scalars(
                select(QuestionVersion).where(
                    QuestionVersion.school_id == school_id,
                    QuestionVersion.id.in_(payload.question_version_ids),
                )
            )
        ).all()
    )
    qv_by_id = {qv.id: qv for qv in qvs}
    ordered_qvs: list[QuestionVersion] = []
    for qvid in payload.question_version_ids:
        qv = qv_by_id.get(qvid)
        if qv is None:
            raise AppError(
                404,
                "QUESTION_VERSION_NOT_FOUND",
                f"QuestionVersion {qvid} not found.",
            )
        q = await db.scalar(
            select(Question).where(
                Question.school_id == school_id,
                Question.id == qv.question_id,
            )
        )
        if q is None:
            raise AppError(404, "QUESTION_NOT_FOUND", "Source question not found.")
        if q.owner_teacher_id != teacher.id and teacher.role != UserRole.SCHOOL_ADMIN:
            await _verify_question_access(
                db, school_id=school_id, teacher=teacher, question=q
            )
        if q.question_bank_id:
            if q.question_bank_id not in banks:
                banks[q.question_bank_id] = await _get_bank_with_access(
                    db, school_id=school_id, teacher=teacher, bank_id=q.question_bank_id
                )
            bank = banks[q.question_bank_id]
            if bank.subject_id != exam.subject_id:
                raise AppError(422, "SUBJECT_MISMATCH", "Select a question from the exam subject.")
            if not bank.is_saved or not qv.is_bank_approved or q.current_version_id != qv.id:
                raise AppError(409, "QUESTION_NOT_READY", "Import the latest saved and reviewed question.")
        ordered_qvs.append(qv)

    existing_eqs = list(
        (
            await db.scalars(
                select(ExamQuestion)
                .where(
                    ExamQuestion.school_id == school_id,
                    ExamQuestion.exam_version_id == draft_version.id,
                )
                .order_by(ExamQuestion.display_order.asc())
            )
        ).all()
    )
    if {eq.source_question_version_id for eq in existing_eqs}.intersection(payload.question_version_ids):
        raise AppError(409, "ALREADY_IMPORTED", "One or more selected questions are already in this exam.")
    used_labels = {eq.label.strip().lower() for eq in existing_eqs}
    next_order = max((eq.display_order for eq in existing_eqs), default=0) + 1

    def _next_unique_label(preferred: str) -> str:
        clean = preferred.strip()
        if clean and clean.lower() not in used_labels:
            used_labels.add(clean.lower())
            return clean
        idx = 1
        while f"q{idx}" in used_labels:
            idx += 1
        candidate = f"Q{idx}"
        used_labels.add(candidate.lower())
        return candidate

    imported_responses: list[ExamQuestionResponse] = []
    for qv in ordered_qvs:
        label = _next_unique_label(qv.label)
        approved_key = await db.scalar(
            select(AnswerKey)
            .where(
                AnswerKey.school_id == school_id,
                AnswerKey.question_version_id == qv.id,
                AnswerKey.is_approved.is_(True),
            )
            .order_by(AnswerKey.key_version.desc())
            .limit(1)
        )
        latest_key = approved_key or await db.scalar(
            select(AnswerKey)
            .where(
                AnswerKey.school_id == school_id,
                AnswerKey.question_version_id == qv.id,
            )
            .order_by(AnswerKey.key_version.desc())
            .limit(1)
        )

        eq = ExamQuestion(
            school_id=school_id,
            exam_version_id=draft_version.id,
            source_question_id=qv.question_id,
            source_question_version_id=qv.id,
            pinned_answer_key_id=approved_key.id if approved_key else None,
            choice_group_id=None,
            display_order=next_order,
            label=label,
            subpart=None,
            prompt_text=qv.prompt_text,
            diagram_media_id=qv.media_id,
            max_marks=qv.max_marks,
            mark_step=qv.mark_step,
            criteria_json=approved_key.criteria_json if approved_key else None,
            is_required=payload.is_required,
        )
        db.add(eq)
        await db.flush()
        next_order += 1

        ak_resp = (
            _to_answer_key_response(latest_key, qv.question_id)
            if latest_key is not None
            else None
        )
        imported_responses.append(
            _to_exam_question_response(eq, latest_answer_key=ak_resp)
        )

    if payload.update_exam_total_marks:
        all_eqs = list(
            (
                await db.scalars(
                    select(ExamQuestion).where(
                        ExamQuestion.school_id == school_id,
                        ExamQuestion.exam_version_id == draft_version.id,
                    )
                )
            ).all()
        )
        choice_groups = list(
            (
                await db.scalars(
                    select(ChoiceGroup).where(
                        ChoiceGroup.school_id == school_id,
                        ChoiceGroup.exam_version_id == draft_version.id,
                    )
                )
            ).all()
        )
        cg_map = {cg.id: cg for cg in choice_groups}
        grouped: dict[UUID, list[ExamQuestion]] = {}
        new_total = Decimal("0.00")
        for eq_item in all_eqs:
            if eq_item.choice_group_id and eq_item.choice_group_id in cg_map:
                grouped.setdefault(eq_item.choice_group_id, []).append(eq_item)
            elif eq_item.is_required:
                new_total += Decimal(str(eq_item.max_marks))
        for cg_id, items in grouped.items():
            if items:
                cg = cg_map[cg_id]
                new_total += Decimal(cg.required_count) * Decimal(str(items[0].max_marks))
        new_total = new_total.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
        if new_total > Decimal("0"):
            exam.total_marks = new_total
            draft_version.total_marks = new_total

    exam.etag += 1
    exam.updated_at = datetime.now(timezone.utc)

    await write_audit_log(
        db,
        school_id=school_id,
        actor_type="TEACHER",
        actor_id=teacher.id,
        action="EXAM_IMPORT_QUESTIONS",
        resource_type="exams",
        resource_id=exam.id,
        revision=draft_version.paper_revision,
        request_id=request_id,
        metadata={
            "imported_count": len(imported_responses),
            "question_version_ids": [str(x) for x in payload.question_version_ids],
        },
    )
    await db.commit()

    return exam.etag, ExamImportQuestionsResponse(
        exam_id=exam.id,
        exam_version_id=draft_version.id,
        imported_count=len(imported_responses),
        exam_total_marks=exam.total_marks,
        questions=imported_responses,
    )


async def _create_ai_draft_answer_key(
    session: AsyncSession,
    *,
    school_id: UUID,
    question: Question,
    qv: QuestionVersion,
    reference_text: str,
    criteria: list[RubricCriterionDef],
    created_by_teacher_id: UUID,
    actor_type: str,
    actor_id: UUID | None,
    request_id: str,
) -> AnswerKey:
    validate_rubric_definition(criteria, qv.max_marks, qv.mark_step)
    max_key_ver = await session.scalar(
        select(func.max(AnswerKey.key_version)).where(
            AnswerKey.school_id == school_id,
            AnswerKey.question_version_id == qv.id,
        )
    )
    next_ver = int(max_key_ver or 0) + 1
    ak = AnswerKey(
        school_id=school_id,
        question_version_id=qv.id,
        key_version=next_ver,
        source=AnswerKeySource.AI_DRAFT,
        reference_text=reference_text.strip(),
        supporting_media_id=None,
        criteria_json=[c.model_dump(mode="json") for c in criteria],
        is_approved=False,
        approved_by_teacher_id=None,
        approved_at=None,
        created_by_teacher_id=created_by_teacher_id,
    )
    session.add(ak)
    await session.flush()

    await write_audit_log(
        session,
        school_id=school_id,
        actor_type=actor_type,
        actor_id=actor_id,
        action="ANSWER_KEY_AI_DRAFT_CREATED",
        resource_type="answer_keys",
        resource_id=ak.id,
        revision=ak.key_version,
        request_id=request_id,
        metadata={"question_id": str(question.id), "question_version_id": str(qv.id)},
    )
    return ak


async def generate_answer_key(
    db: AsyncSession,
    *,
    school_id: UUID,
    teacher: Teacher,
    question_id: UUID,
    use_cloud_ai: bool,
    settings: Settings,
    request_id: str,
) -> tuple[int, GenerateKeyResponse]:
    question = await db.scalar(
        select(Question).where(
            Question.school_id == school_id,
            Question.id == question_id,
        )
    )
    if question is None:
        raise AppError(404, "QUESTION_NOT_FOUND", "Question not found.")

    if question.owner_teacher_id != teacher.id and teacher.role != UserRole.SCHOOL_ADMIN:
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

    if use_cloud_ai and settings.CLOUD_AI_ENABLED:
        try:
            from backend.app.services.groq_client import GroqClient
        except ImportError:
            GroqClient = None  # type: ignore[assignment,misc]

        if GroqClient is not None:
            forbidden = await _collect_forbidden_values(
                db, school_id=school_id, teacher_id=teacher.id
            )
            try:
                client = GroqClient(settings)
                groq_res = await client.generate_answer_key(
                    question_label=qv.label,
                    prompt_text=qv.prompt_text,
                    max_marks=Decimal(str(qv.max_marks)),
                    mark_step=Decimal(str(qv.mark_step)),
                    forbidden_values=forbidden,
                )
            except Exception as exc:
                logger.warning("Cloud AI generate_answer_key failed, queuing worker job: %s", exc)
                groq_res = None

            if groq_res and groq_res.get("reference_text") and groq_res.get("criteria"):
                try:
                    criteria_defs = [
                        RubricCriterionDef.model_validate(c)
                        for c in groq_res["criteria"]
                    ]
                    ak = await _create_ai_draft_answer_key(
                        db,
                        school_id=school_id,
                        question=question,
                        qv=qv,
                        reference_text=str(groq_res["reference_text"]),
                        criteria=criteria_defs,
                        created_by_teacher_id=teacher.id,
                        actor_type="TEACHER",
                        actor_id=teacher.id,
                        request_id=request_id,
                    )
                    await db.commit()
                    await db.refresh(ak)
                    return 201, GenerateKeyResponse(
                        question_id=question.id,
                        question_version_id=qv.id,
                        status="CREATED",
                        answer_key=_to_answer_key_response(ak, question.id),
                        job_id=None,
                    )
                except ValueError as exc:
                    logger.warning("Cloud AI answer key rubric validation failed, queuing worker: %s", exc)

    job = await enqueue_job(
        db,
        school_id=school_id,
        kind=TaskKind.GENERATE_ANSWER_KEY,
        target_queue=TargetQueue.KAGGLE_GPU,
        idempotency_key=f"gen_key:{qv.id}:{uuid4()}",
        target_entity_type="questions",
        target_entity_id=question.id,
        target_revision=qv.version_num,
        payload={
            "question_id": str(question.id),
            "question_version_id": str(qv.id),
            "label": qv.label,
            "prompt_text": qv.prompt_text,
            "question_type": qv.question_type,
            "max_marks": format_mark(Decimal(str(qv.max_marks))),
            "mark_step": format_mark(Decimal(str(qv.mark_step))),
            "requested_by_teacher_id": str(teacher.id),
        },
        priority=5,
    )
    await write_audit_log(
        db,
        school_id=school_id,
        actor_type="TEACHER",
        actor_id=teacher.id,
        action="ANSWER_KEY_GENERATE_QUEUED",
        resource_type="questions",
        resource_id=question.id,
        revision=qv.version_num,
        request_id=request_id,
        metadata={"job_id": str(job.id)},
    )
    await db.commit()
    return 202, GenerateKeyResponse(
        question_id=question.id,
        question_version_id=qv.id,
        status="QUEUED",
        answer_key=None,
        job_id=job.id,
    )


# ---------------------------------------------------------------------------
# Worker Job Result & Fail Handlers
# ---------------------------------------------------------------------------


async def handle_extract_pdf_text_result(
    session: AsyncSession,
    job: AIJob,
    output: dict[str, Any],
    storage: StorageBackend | None = None,
) -> None:
    """Result handler for EXTRACT_PDF_TEXT on question bank PDFs."""
    payload_dict = dict(job.payload_json or {})
    bank_id = _parse_uuid(payload_dict.get("bank_id"))
    if bank_id is None:
        return

    parsed = PdfExtractResultPayload.model_validate(output)
    bank = await session.scalar(
        select(QuestionBank).where(
            QuestionBank.school_id == job.school_id,
            QuestionBank.id == bank_id,
        )
    )
    if bank is None:
        return

    bf_id = _parse_uuid(payload_dict.get("bank_file_id"))
    bf = await session.scalar(
        select(BankFile).where(
            BankFile.school_id == job.school_id,
            BankFile.question_bank_id == bank.id,
            BankFile.id == bf_id if bf_id else BankFile.media_id == parsed.source_media_id,
        )
    )
    warnings: list[str] = []
    if any(p.needs_ocr_fallback for p in parsed.pages):
        warnings.append("LOW_TEXT_PDF_NEEDS_OCR_FALLBACK")
    if bf is not None:
        bf.page_count = parsed.page_count
        bf.extraction_status = "EXTRACTED"
        bf.warnings_json = warnings

    combined_text = "\n".join(p.text for p in parsed.pages if p.text.strip())
    if not combined_text and parsed.extracted_questions:
        combined_text = "\n".join(
            f"{q.get('label', 'Q')} {q.get('prompt_text', '')}".strip()
            for q in parsed.extracted_questions
        )

    summary = dict(bank.analysis_summary_json or {})
    extracted = [
        item
        for item in list(summary.get("extracted_texts") or [])
        if str(item.get("bank_file_id")) != str(bf.id if bf else parsed.source_media_id)
    ]
    extracted.append(
        {
            "bank_file_id": str(bf.id if bf else parsed.source_media_id),
            "file_order": bf.file_order if bf else 1,
            "source_type": "DIGITAL_PDF",
            "page_count": parsed.page_count,
            "text": combined_text,
            "extracted_questions": parsed.extracted_questions,
            "warnings": warnings,
        }
    )
    summary["extracted_texts"] = extracted
    bank.analysis_summary_json = summary
    await session.flush()

    all_files = list(
        (
            await session.scalars(
                select(BankFile).where(
                    BankFile.school_id == job.school_id,
                    BankFile.question_bank_id == bank.id,
                )
            )
        ).all()
    )
    if all_files and all(f.extraction_status == "EXTRACTED" for f in all_files):
        await _finalize_or_enqueue_bank_analysis(session, bank)


async def handle_ocr_printed_scan_result(
    session: AsyncSession,
    job: AIJob,
    output: dict[str, Any],
    storage: StorageBackend | None = None,
) -> None:
    """Result handler for OCR_PRINTED_SCAN on question bank scan images."""
    payload_dict = dict(job.payload_json or {})
    bank_id = _parse_uuid(payload_dict.get("bank_id"))
    if bank_id is None:
        return

    parsed = OcrResultPayload.model_validate(output)
    bank = await session.scalar(
        select(QuestionBank).where(
            QuestionBank.school_id == job.school_id,
            QuestionBank.id == bank_id,
        )
    )
    if bank is None:
        return

    bf_id = _parse_uuid(payload_dict.get("bank_file_id"))
    bf = await session.scalar(
        select(BankFile).where(
            BankFile.school_id == job.school_id,
            BankFile.question_bank_id == bank.id,
            BankFile.id == bf_id if bf_id else BankFile.media_id == _parse_uuid(payload_dict.get("media_id")),
        )
    )
    if bf is not None:
        bf.extraction_status = "EXTRACTED"
        bf.warnings_json = list(parsed.warnings)

    summary = dict(bank.analysis_summary_json or {})
    extracted = [
        item
        for item in list(summary.get("extracted_texts") or [])
        if str(item.get("bank_file_id")) != str(bf.id if bf else payload_dict.get("media_id"))
    ]
    extracted.append(
        {
            "bank_file_id": str(bf.id if bf else payload_dict.get("media_id")),
            "file_order": bf.file_order if bf else 1,
            "source_type": "SCAN_IMAGE",
            "text": parsed.raw_text,
            "warnings": list(parsed.warnings),
        }
    )
    summary["extracted_texts"] = extracted
    bank.analysis_summary_json = summary
    await session.flush()

    all_files = list(
        (
            await session.scalars(
                select(BankFile).where(
                    BankFile.school_id == job.school_id,
                    BankFile.question_bank_id == bank.id,
                )
            )
        ).all()
    )
    if all_files and all(f.extraction_status == "EXTRACTED" for f in all_files):
        await _finalize_or_enqueue_bank_analysis(session, bank)


async def handle_analyze_question_bank_result(
    session: AsyncSession,
    job: AIJob,
    output: dict[str, Any],
    storage: StorageBackend | None = None,
) -> None:
    """Result handler for ANALYZE_QUESTION_BANK."""
    parsed = BankAnalyzeResultPayload.model_validate(output)
    bank = await session.scalar(
        select(QuestionBank).where(
            QuestionBank.school_id == job.school_id,
            QuestionBank.id == parsed.bank_id,
        )
    )
    if bank is None:
        raise AppError(404, "QUESTION_BANK_NOT_FOUND", "Question bank not found.")

    await _materialize_bank_questions(
        session,
        bank=bank,
        raw_questions=parsed.questions,
        summary=parsed.summary,
        duplicate_warnings=parsed.duplicate_warnings,
    )


async def handle_generate_answer_key_result(
    session: AsyncSession,
    job: AIJob,
    output: dict[str, Any],
    storage: StorageBackend | None = None,
) -> None:
    """Result handler for GENERATE_ANSWER_KEY: persists unapproved AI_DRAFT AnswerKey."""
    parsed = KeyDraftResultPayload.model_validate(output)
    question = await session.scalar(
        select(Question).where(
            Question.school_id == job.school_id,
            Question.id == parsed.question_id,
        )
    )
    if question is None:
        raise AppError(404, "QUESTION_NOT_FOUND", "Question not found.")

    qv = await session.scalar(
        select(QuestionVersion).where(
            QuestionVersion.school_id == job.school_id,
            QuestionVersion.id == parsed.question_version_id,
        )
    )
    if qv is None:
        raise AppError(404, "QUESTION_VERSION_NOT_FOUND", "Question version not found.")

    payload_dict = dict(job.payload_json or {})
    creator_id = _parse_uuid(payload_dict.get("requested_by_teacher_id")) or qv.created_by_teacher_id

    await _create_ai_draft_answer_key(
        session,
        school_id=job.school_id,
        question=question,
        qv=qv,
        reference_text=parsed.reference_text,
        criteria=parsed.criteria,
        created_by_teacher_id=creator_id,
        actor_type="WORKER",
        actor_id=job.worker_id,
        request_id=f"job:{job.id}",
    )


async def handle_qbank_job_fail(
    session: AsyncSession,
    job: AIJob,
    error_code: str,
    error_message: str,
    storage: StorageBackend | None = None,
) -> None:
    payload_dict = dict(job.payload_json or {})
    bank_id = _parse_uuid(payload_dict.get("bank_id"))
    if bank_id is None and job.target_entity_type == "question_banks":
        bank_id = job.target_entity_id
    if bank_id is None:
        return

    bank = await session.scalar(
        select(QuestionBank).where(
            QuestionBank.school_id == job.school_id,
            QuestionBank.id == bank_id,
        )
    )
    if bank is not None:
        bank.status = "FAILED"
        bank.updated_at = datetime.now(timezone.utc)
        bf_id = _parse_uuid(payload_dict.get("bank_file_id"))
        if bf_id is not None:
            bf = await session.scalar(
                select(BankFile).where(
                    BankFile.school_id == job.school_id,
                    BankFile.id == bf_id,
                )
            )
            if bf is not None:
                bf.extraction_status = "FAILED"


def register_handlers() -> None:
    """Register M6 Question Bank job handlers with job_service."""
    for kind, fn in (
        (TaskKind.EXTRACT_PDF_TEXT, handle_extract_pdf_text_result),
        (TaskKind.OCR_PRINTED_SCAN, handle_ocr_printed_scan_result),
        (TaskKind.ANALYZE_QUESTION_BANK, handle_analyze_question_bank_result),
        (TaskKind.GENERATE_ANSWER_KEY, handle_generate_answer_key_result),
    ):
        register_job_result_handler(kind, fn)

    for kind in (
        TaskKind.EXTRACT_PDF_TEXT,
        TaskKind.OCR_PRINTED_SCAN,
        TaskKind.ANALYZE_QUESTION_BANK,
    ):
        register_job_fail_handler(kind, handle_qbank_job_fail)
