"""AI/worker grading, teacher rubric decisions, submission approval, roster attendance, and audited reopen."""

from __future__ import annotations

import re
from datetime import datetime, timezone
from decimal import Decimal, ROUND_HALF_UP
from typing import Any
from uuid import UUID

from sqlalchemy import func, select, update
from sqlalchemy.ext.asyncio import AsyncSession

from backend.app.config import Settings, get_settings
from backend.app.core.concurrency import verify_etag
from backend.app.core.errors import AppError
from backend.app.db.models import (
    AIJob,
    Answer,
    AnswerKey,
    AnswerRevision,
    AnswerSpan,
    ChoiceGroup,
    Exam,
    ExamQuestion,
    ExamRoster,
    ExamVersion,
    GradeDecision,
    GradeDraft,
    School,
    Student,
    Submission,
    SubmissionPage,
    Teacher,
)
from backend.app.schemas.submissions import (
    AnswerDecisionPutRequest,
    AnswerGradeResponse,
    ExamRosterPatchRequest,
    ExamRosterResponse,
    GradeDecisionResponse,
    SubmissionReopenRequest,
    SubmissionResponse,
)
from backend.app.services.audit_service import write_audit_log
from backend.app.services.auth_service import verify_class_access
from backend.app.services.groq_client import GroqClient
from backend.app.services.job_service import enqueue_job, register_job_result_handler
from backend.app.services.storage_service import StorageBackend
from backend.app.services.submission_service import (
    visual_reviews,
    _to_submission_response,
    get_answer_with_access,
    get_submission_with_access,
    to_grade_decision_response,
    to_grade_draft_response,
)
from shared.grading_validator import (
    assert_no_forbidden_grading_fields,
    validate_grading_suggestion,
)
from shared.schemas import (
    AttendanceStatus,
    ExamState,
    GradingSuggestionContract,
    JobStatus,
    LiveGradingRequest,
    MappingStatus,
    RubricCriterionDef,
    SubmissionState,
    TargetQueue,
    TaskKind,
    ValidationStatus,
)

_GRADING_HANDLERS_REGISTERED = False


async def _resolve_answer_key(
    db: AsyncSession,
    *,
    school_id: UUID,
    eq: ExamQuestion,
) -> AnswerKey:
    ak: AnswerKey | None = None
    if eq.pinned_answer_key_id is not None:
        ak = await db.scalar(
            select(AnswerKey).where(
                AnswerKey.school_id == school_id,
                AnswerKey.id == eq.pinned_answer_key_id,
            )
        )
    if ak is None and eq.source_question_version_id is not None:
        ak = await db.scalar(
            select(AnswerKey)
            .where(
                AnswerKey.school_id == school_id,
                AnswerKey.question_version_id == eq.source_question_version_id,
                AnswerKey.is_approved.is_(True),
            )
            .order_by(AnswerKey.key_version.desc())
            .limit(1)
        )
    if ak is None:
        raise AppError(
            422,
            "ANSWER_KEY_MISSING",
            f"No approved answer key found for question {eq.label!r}.",
        )
    return ak


async def _collect_forbidden_pii_values(
    db: AsyncSession,
    *,
    school_id: UUID,
    sub: Submission,
) -> list[str]:
    """Collect student/school PII strings solely for outbound prompt leak assertions."""
    vals: list[str] = []
    school = await db.scalar(select(School).where(School.id == school_id))
    if school is not None and school.name:
        vals.append(school.name)
    roster = await db.scalar(
        select(ExamRoster).where(
            ExamRoster.school_id == school_id,
            ExamRoster.id == sub.exam_roster_id,
        )
    )
    if roster is not None:
        if roster.roll_number:
            rn = str(roster.roll_number).strip()
            if not rn.isdigit() or len(rn) >= 5:
                vals.append(rn)
        student = await db.scalar(
            select(Student).where(
                Student.school_id == school_id,
                Student.id == roster.student_id,
            )
        )
        if student is not None:
            if student.display_name:
                vals.append(student.display_name)
            if student.school_record_id:
                vals.append(student.school_record_id)
    return vals


async def _check_visual_review(db: AsyncSession, school_id: UUID, ans: Answer, eq: ExamQuestion,
                               criteria_defs: list[RubricCriterionDef]) -> None:
    review = (await visual_reviews(db, school_id, [ans.id])).get(ans.id, [])
    instructions = " ".join([eq.prompt_text or "", *(c.description for c in criteria_defs)])
    visual_task = re.search(r"\b(?:diagram[s]?|sketch|draw|plot|illustrate|graph[s]?|flowchart)\b",
                            instructions, re.I)
    if review or visual_task or ans.mapping_status == MappingStatus.AMBIGUOUS:
        raise AppError(422, "VISUAL_REVIEW_REQUIRED",
                       "Check the original scan and score this answer manually using the rubric.")


async def grade_answer(
    db: AsyncSession,
    *,
    school_id: UUID,
    teacher: Teacher,
    answer_id: UUID,
    force_worker: bool = False,
    settings: Settings | None = None,
    request_id: str,
) -> tuple[int, AnswerGradeResponse]:
    cfg = settings or get_settings()
    ans, sub, _ = await get_answer_with_access(
        db, school_id=school_id, teacher=teacher, answer_id=answer_id
    )
    if sub.state == SubmissionState.APPROVED:
        raise AppError(
            409,
            "SUBMISSION_APPROVED",
            "Cannot re-grade an already approved submission.",
        )

    eq = await db.scalar(
        select(ExamQuestion).where(
            ExamQuestion.school_id == school_id,
            ExamQuestion.id == ans.exam_question_id,
        )
    )
    if eq is None:
        raise AppError(404, "EXAM_QUESTION_NOT_FOUND", "Exam question not found.")

    ak = await _resolve_answer_key(db, school_id=school_id, eq=eq)

    if ans.current_revision_num == 0:
        raise AppError(
            422,
            "TRANSCRIPT_MISSING",
            "Answer has no transcript revision yet; run OCR or edit transcript first.",
        )
    latest_rev = await db.scalar(
        select(AnswerRevision).where(
            AnswerRevision.school_id == school_id,
            AnswerRevision.answer_id == ans.id,
            AnswerRevision.revision_num == ans.current_revision_num,
        )
    )
    if latest_rev is None:
        raise AppError(422, "TRANSCRIPT_MISSING", "Latest answer revision not found.")

    raw_criteria = eq.criteria_json if eq.criteria_json is not None else ak.criteria_json
    criteria_defs = [RubricCriterionDef.model_validate(c) for c in raw_criteria]

    await _check_visual_review(db, school_id, ans, eq, criteria_defs)

    live_req = LiveGradingRequest(
        answer_id=str(ans.id),
        text_revision=latest_rev.revision_num,
        key_version=ak.key_version,
        question_label=eq.label,
        question_text=eq.prompt_text,
        reference_answer=ak.reference_text,
        max_marks=eq.max_marks,
        mark_step=eq.mark_step,
        transcript_text=latest_rev.transcript_text,
        criteria=criteria_defs,
    )
    forbidden_values = await _collect_forbidden_pii_values(db, school_id=school_id, sub=sub)

    suggestion: GradingSuggestionContract | None = None
    if not force_worker:
        client = GroqClient(cfg)
        suggestion = await client.grade_answer(live_req, forbidden_values=forbidden_values)

    if suggestion is not None:
        validated = validate_grading_suggestion(live_req, suggestion)
        draft = GradeDraft(
            school_id=school_id,
            answer_id=ans.id,
            answer_revision_id=latest_rev.id,
            answer_key_id=ak.id,
            model_id=cfg.cloud_model,
            prompt_version=f"{cfg.CLOUD_AI_PROVIDER}_rubric_v1",
            criteria_json=[c.model_dump(mode="json") for c in validated.criteria],
            raw_total=validated.raw_total,
            ai_confidence=suggestion.ai_confidence,
            warnings_json=validated.warnings,
            validation_status=validated.validation_status,
            rejection_reasons_json=validated.rejection_reasons,
            is_stale=False,
        )
        db.add(draft)
        await db.flush()
        ans.current_draft_id = draft.id
        ans.etag += 1
        ans.updated_at = datetime.now(timezone.utc)

        await write_audit_log(
            db,
            school_id=school_id,
            actor_type="TEACHER",
            actor_id=teacher.id,
            action="ANSWER_GRADE_INLINE",
            resource_type="grade_drafts",
            resource_id=draft.id,
            revision=latest_rev.revision_num,
            request_id=request_id,
            metadata={
                "answer_id": str(ans.id),
                "validation_status": validated.validation_status.value,
                "model_id": cfg.cloud_model,
            },
        )
        await db.commit()
        await db.refresh(draft)
        return (
            200,
            AnswerGradeResponse(
                mode="inline_xai" if cfg.CLOUD_AI_PROVIDER == "xai" else "inline_groq",
                answer_id=ans.id,
                draft=to_grade_draft_response(draft),
            ),
        )

    # Groq disabled/unavailable/failed -> queue GRADE_ANSWER on KAGGLE_GPU
    existing_active = await db.scalar(
        select(AIJob).where(
            AIJob.school_id == school_id,
            AIJob.target_entity_type == "answers",
            AIJob.target_entity_id == ans.id,
            AIJob.target_revision == latest_rev.revision_num,
            AIJob.kind == TaskKind.GRADE_ANSWER,
            AIJob.status.in_([JobStatus.QUEUED, JobStatus.CLAIMED, JobStatus.RUNNING]),
        )
    )
    if existing_active is not None:
        return (
            202,
            AnswerGradeResponse(
                mode="queued_worker",
                answer_id=ans.id,
                job_id=existing_active.id,
            ),
        )

    prior_count = int(
        (
            await db.scalar(
                select(func.count())
                .select_from(AIJob)
                .where(
                    AIJob.school_id == school_id,
                    AIJob.target_entity_type == "answers",
                    AIJob.target_entity_id == ans.id,
                    AIJob.target_revision == latest_rev.revision_num,
                    AIJob.kind == TaskKind.GRADE_ANSWER,
                )
            )
        )
        or 0
    )

    job_payload: dict[str, Any] = {
        **live_req.model_dump(mode="json"),
        "answer_revision_id": str(latest_rev.id),
        "answer_key_id": str(ak.id),
        "submission_id": str(sub.id),
    }
    assert_no_forbidden_grading_fields(job_payload)

    job = await enqueue_job(
        db,
        school_id=school_id,
        kind=TaskKind.GRADE_ANSWER,
        target_queue=TargetQueue.KAGGLE_GPU,
        idempotency_key=f"grade_ans:{ans.id}:r{latest_rev.revision_num}:k{ak.key_version}:seq{prior_count}",
        target_entity_type="answers",
        target_entity_id=ans.id,
        target_revision=latest_rev.revision_num,
        payload=job_payload,
        priority=3,
        commit=False,
    )
    await write_audit_log(
        db,
        school_id=school_id,
        actor_type="TEACHER",
        actor_id=teacher.id,
        action="ANSWER_GRADE_QUEUED",
        resource_type="ai_jobs",
        resource_id=job.id,
        revision=latest_rev.revision_num,
        request_id=request_id,
        metadata={"answer_id": str(ans.id)},
    )
    await db.commit()
    return (
        202,
        AnswerGradeResponse(
            mode="queued_worker",
            answer_id=ans.id,
            job_id=job.id,
        ),
    )


async def _handle_grade_answer_result(
    session: AsyncSession,
    job: AIJob,
    output: dict[str, Any],
    storage: StorageBackend | None,
) -> None:
    suggestion = GradingSuggestionContract.model_validate(output)
    if suggestion.answer_id != str(job.target_entity_id) or suggestion.text_revision != job.target_revision:
        raise AppError(409, "RESULT_TARGET_MISMATCH", "Grade belongs to another answer or transcript.")
    ans = await session.scalar(
        select(Answer).where(
            Answer.school_id == job.school_id,
            Answer.id == job.target_entity_id,
        )
    )
    if ans is None:
        raise AppError(404, "ANSWER_NOT_FOUND", "Target answer not found.")

    eq = await session.scalar(
        select(ExamQuestion).where(
            ExamQuestion.school_id == job.school_id,
            ExamQuestion.id == ans.exam_question_id,
        )
    )
    if eq is None:
        raise AppError(404, "EXAM_QUESTION_NOT_FOUND", "Exam question not found.")

    ak = await _resolve_answer_key(session, school_id=job.school_id, eq=eq)
    rev_num = suggestion.text_revision
    latest_rev = await session.scalar(
        select(AnswerRevision).where(
            AnswerRevision.school_id == job.school_id,
            AnswerRevision.answer_id == ans.id,
            AnswerRevision.revision_num == rev_num,
        )
    )
    if latest_rev is None:
        raise AppError(409, "STALE_TARGET_REVISION", "Answer revision not found.")

    raw_criteria = eq.criteria_json if eq.criteria_json is not None else ak.criteria_json
    criteria_defs = [RubricCriterionDef.model_validate(c) for c in raw_criteria]

    await _check_visual_review(session, job.school_id, ans, eq, criteria_defs)

    live_req = LiveGradingRequest(
        answer_id=str(ans.id),
        text_revision=latest_rev.revision_num,
        key_version=ak.key_version,
        question_label=eq.label,
        question_text=eq.prompt_text,
        reference_answer=ak.reference_text,
        max_marks=eq.max_marks,
        mark_step=eq.mark_step,
        transcript_text=latest_rev.transcript_text,
        criteria=criteria_defs,
    )
    validated = validate_grading_suggestion(live_req, suggestion)

    model_id = str(output.get("model_id") or "kaggle_gpu_vlm")[:128]
    draft = GradeDraft(
        school_id=job.school_id,
        answer_id=ans.id,
        answer_revision_id=latest_rev.id,
        answer_key_id=ak.id,
        model_id=model_id,
        prompt_version="worker_rubric_v1",
        criteria_json=[c.model_dump(mode="json") for c in validated.criteria],
        raw_total=validated.raw_total,
        ai_confidence=suggestion.ai_confidence,
        warnings_json=validated.warnings,
        validation_status=validated.validation_status,
        rejection_reasons_json=validated.rejection_reasons,
        is_stale=False,
    )
    session.add(draft)
    await session.flush()
    ans.current_draft_id = draft.id
    ans.etag += 1
    ans.updated_at = datetime.now(timezone.utc)


async def put_answer_decision(
    db: AsyncSession,
    *,
    school_id: UUID,
    teacher: Teacher,
    answer_id: UUID,
    payload: AnswerDecisionPutRequest,
    if_match_header: str | None,
    request_id: str,
) -> tuple[int, GradeDecisionResponse]:
    ans, sub, _ = await get_answer_with_access(
        db, school_id=school_id, teacher=teacher, answer_id=answer_id
    )
    verify_etag(ans.etag, if_match_header, payload.expected_etag)

    if sub.state == SubmissionState.APPROVED:
        raise AppError(
            409,
            "SUBMISSION_APPROVED",
            "Cannot modify grade decisions on an approved submission.",
        )

    eq = await db.scalar(
        select(ExamQuestion).where(
            ExamQuestion.school_id == school_id,
            ExamQuestion.id == ans.exam_question_id,
        )
    )
    if eq is None:
        raise AppError(404, "EXAM_QUESTION_NOT_FOUND", "Exam question not found.")

    if ans.current_revision_num == 0:
        if ans.mapping_status == MappingStatus.CONFIRMED_BLANK:
            blank_rev = AnswerRevision(
                school_id=school_id,
                answer_id=ans.id,
                revision_num=1,
                transcript_text="",
                editor_teacher_id=teacher.id,
                edit_reason="Confirmed blank",
            )
            db.add(blank_rev)
            await db.flush()
            ans.current_revision_num = 1
        else:
            raise AppError(
                422,
                "TRANSCRIPT_MISSING",
                "Answer has no transcript revision yet; resolve spans/text or take manual control first.",
            )

    latest_rev = await db.scalar(
        select(AnswerRevision).where(
            AnswerRevision.school_id == school_id,
            AnswerRevision.answer_id == ans.id,
            AnswerRevision.revision_num == ans.current_revision_num,
        )
    )
    if latest_rev is None:
        raise AppError(422, "TRANSCRIPT_MISSING", "Latest answer revision not found.")

    # Resolve rubric criteria
    if eq.criteria_json is not None:
        raw_criteria = eq.criteria_json
    else:
        ak = await _resolve_answer_key(db, school_id=school_id, eq=eq)
        raw_criteria = ak.criteria_json
    criteria_defs = [RubricCriterionDef.model_validate(c) for c in raw_criteria]
    expected_by_id = {c.id: c for c in criteria_defs}

    seen_ids: set[str] = set()
    mark_step = Decimal(str(eq.mark_step)).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
    eq_max = Decimal(str(eq.max_marks)).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
    total_marks = Decimal("0.00")
    normalized_items: list[dict[str, Any]] = []

    for item in payload.criterion_marks:
        cid = item.id.strip()
        if cid in seen_ids:
            raise AppError(422, "DUPLICATE_CRITERION", f"Duplicate criterion id {cid!r}.")
        seen_ids.add(cid)
        c_def = expected_by_id.get(cid)
        if c_def is None:
            raise AppError(422, "UNKNOWN_CRITERION", f"Unknown criterion id {cid!r}.")

        m = Decimal(str(item.marks)).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
        if m < Decimal("0") or m > c_def.max_marks:
            raise AppError(
                422,
                "INVALID_CRITERION_MARKS",
                f"Criterion {cid!r} marks {m} out of bounds [0, {c_def.max_marks}].",
            )
        if (m % mark_step) != Decimal("0"):
            raise AppError(
                422,
                "INVALID_MARK_STEP",
                f"Criterion {cid!r} marks {m} must be divisible by mark_step {mark_step}.",
            )
        if c_def.allowed_scores and m not in c_def.allowed_scores:
            raise AppError(
                422,
                "INVALID_CRITERION_MARKS",
                f"Criterion {cid!r} marks {m} not in allowed_scores.",
            )
        total_marks += m
        normalized_items.append(
            {
                "id": cid,
                "marks": str(m),
                "evidence": item.evidence,
            }
        )

    missing_ids = [c.id for c in criteria_defs if c.id not in seen_ids]
    if missing_ids:
        raise AppError(
            422,
            "MISSING_CRITERION_MARKS",
            f"Missing marks for rubric criteria: {missing_ids}",
        )

    total_marks = total_marks.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
    if total_marks < Decimal("0") or total_marks > eq_max:
        raise AppError(
            422,
            "INVALID_TOTAL_MARKS",
            f"Total marks {total_marks} exceeds question max_marks {eq_max}.",
        )

    # Check override_reason if a current non-stale VALID draft exists and marks differ
    draft_id = payload.optional_draft_id or ans.current_draft_id
    draft: GradeDraft | None = None
    if draft_id is not None:
        draft = await db.scalar(
            select(GradeDraft).where(
                GradeDraft.school_id == school_id,
                GradeDraft.id == draft_id,
                GradeDraft.answer_id == ans.id,
            )
        )

    if (
        draft is not None
        and not draft.is_stale
        and draft.validation_status == ValidationStatus.VALID
        and draft.answer_revision_id == latest_rev.id
    ):
        draft_total = Decimal(str(draft.raw_total)).quantize(
            Decimal("0.01"), rounding=ROUND_HALF_UP
        )
        draft_crit_map = {
            str(c["id"]): Decimal(str(c["marks"])).quantize(
                Decimal("0.01"), rounding=ROUND_HALF_UP
            )
            for c in (draft.criteria_json or [])
        }
        teacher_crit_map = {
            str(c["id"]): Decimal(str(c["marks"])).quantize(
                Decimal("0.01"), rounding=ROUND_HALF_UP
            )
            for c in normalized_items
        }
        if total_marks != draft_total or teacher_crit_map != draft_crit_map:
            if not (payload.override_reason and payload.override_reason.strip()):
                raise AppError(
                    422,
                    "OVERRIDE_REASON_REQUIRED",
                    "override_reason is required when marks differ from valid AI draft.",
                )

    now = datetime.now(timezone.utc)
    # Clear prior is_current before inserting new is_current=True (partial unique index guard)
    await db.execute(
        update(GradeDecision)
        .where(
            GradeDecision.school_id == school_id,
            GradeDecision.answer_id == ans.id,
            GradeDecision.is_current.is_(True),
        )
        .values(is_current=False)
    )
    await db.flush()

    dec = GradeDecision(
        school_id=school_id,
        answer_id=ans.id,
        answer_revision_id=latest_rev.id,
        optional_draft_id=draft.id if draft is not None else None,
        is_counted=payload.is_counted,
        criterion_marks_json=normalized_items,
        total_marks=total_marks,
        override_reason=payload.override_reason.strip() if payload.override_reason else None,
        reviewer_teacher_id=teacher.id,
        decided_at=now,
        is_current=True,
    )
    db.add(dec)
    await db.flush()

    ans.current_decision_id = dec.id
    ans.etag += 1
    ans.updated_at = now

    await write_audit_log(
        db,
        school_id=school_id,
        actor_type="TEACHER",
        actor_id=teacher.id,
        action="ANSWER_DECISION_PUT",
        resource_type="grade_decisions",
        resource_id=dec.id,
        revision=latest_rev.revision_num,
        reason=dec.override_reason,
        request_id=request_id,
        metadata={
            "answer_id": str(ans.id),
            "total_marks": str(total_marks),
            "is_counted": dec.is_counted,
        },
    )
    await db.commit()
    await db.refresh(dec)
    return ans.etag, to_grade_decision_response(dec)


async def approve_submission(
    db: AsyncSession,
    *,
    school_id: UUID,
    teacher: Teacher,
    submission_id: UUID,
    expected_etag: int | str | None,
    if_match_header: str | None,
    request_id: str,
) -> SubmissionResponse:
    sub, _ = await get_submission_with_access(
        db, school_id=school_id, teacher=teacher, submission_id=submission_id
    )
    verify_etag(sub.etag, if_match_header, expected_etag)

    if sub.state == SubmissionState.APPROVED:
        raise AppError(409, "SUBMISSION_ALREADY_APPROVED", "Submission is already approved.")
    if sub.state == SubmissionState.PROCESSING:
        raise AppError(
            409,
            "SUBMISSION_PROCESSING",
            "Cannot approve submission while processing jobs are active.",
        )
    if sub.state == SubmissionState.NEEDS_INPUT:
        raise AppError(
            409,
            "SUBMISSION_NEEDS_INPUT",
            "Submission has unresolved mapping/blank issues (NEEDS_INPUT); resolve before approval.",
        )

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
    cgs = list(
        (
            await db.scalars(
                select(ChoiceGroup).where(
                    ChoiceGroup.school_id == school_id,
                    ChoiceGroup.exam_version_id == sub.exam_version_id,
                )
            )
        ).all()
    )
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
    ans_by_eq = {a.exam_question_id: a for a in answers}

    for ans in answers:
        if ans.mapping_status in (MappingStatus.AMBIGUOUS, MappingStatus.POTENTIALLY_BLANK):
            raise AppError(
                422,
                "UNRESOLVED_ANSWER_MAPPING",
                f"Answer {ans.id} has unresolved mapping_status {ans.mapping_status.value}.",
            )

    answer_ids = [a.id for a in answers]
    current_decs_by_ans: dict[UUID, GradeDecision] = {}
    if answer_ids:
        decs = (
            await db.scalars(
                select(GradeDecision).where(
                    GradeDecision.school_id == school_id,
                    GradeDecision.answer_id.in_(answer_ids),
                    GradeDecision.is_current.is_(True),
                )
            )
        ).all()
        current_decs_by_ans = {d.answer_id: d for d in decs}

    counted_decisions: list[GradeDecision] = []

    for eq in eqs:
        if not eq.is_required:
            continue
        ans = ans_by_eq.get(eq.id)
        if ans is None:
            raise AppError(
                422,
                "MISSING_ANSWER",
                f"Required question {eq.label!r} is missing an answer record.",
            )
        dec = current_decs_by_ans.get(ans.id)
        if dec is None or ans.current_decision_id != dec.id or not dec.is_counted:
            raise AppError(
                422,
                "MISSING_GRADE_DECISION",
                f"Required question {eq.label!r} lacks a counted current grade decision.",
            )
        counted_decisions.append(dec)

    for cg in cgs:
        group_eqs = [eq for eq in eqs if eq.choice_group_id == cg.id]
        group_counted: list[GradeDecision] = []
        for eq in group_eqs:
            ans = ans_by_eq.get(eq.id)
            if ans is None:
                continue
            dec = current_decs_by_ans.get(ans.id)
            if dec is not None and ans.current_decision_id == dec.id and dec.is_counted:
                group_counted.append(dec)
        if len(group_counted) != cg.required_count:
            raise AppError(
                422,
                "CHOICE_GROUP_COUNT_MISMATCH",
                f"Choice group {cg.group_code!r} requires exactly {cg.required_count} counted decisions, got {len(group_counted)}.",
            )
        counted_decisions.extend(group_counted)

    total_awarded = sum(
        (Decimal(str(d.total_marks)) for d in counted_decisions),
        Decimal("0.00"),
    ).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)

    now = datetime.now(timezone.utc)
    sub.total_awarded_marks = total_awarded
    sub.state = SubmissionState.APPROVED
    sub.approved_by_teacher_id = teacher.id
    sub.approved_at = now
    sub.etag += 1
    sub.updated_at = now

    await write_audit_log(
        db,
        school_id=school_id,
        actor_type="TEACHER",
        actor_id=teacher.id,
        action="SUBMISSION_APPROVE",
        resource_type="submissions",
        resource_id=sub.id,
        revision=sub.revision,
        request_id=request_id,
        metadata={"total_awarded_marks": str(total_awarded)},
    )
    await db.commit()
    await db.refresh(sub)
    return _to_submission_response(sub)


async def list_exam_roster(
    db: AsyncSession,
    *,
    school_id: UUID,
    teacher: Teacher,
    exam_id: UUID,
) -> list[ExamRosterResponse]:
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
    if exam.current_version_id is None:
        return []

    rows = (
        await db.execute(
            select(ExamRoster, Student)
            .outerjoin(
                Student,
                (Student.school_id == ExamRoster.school_id)
                & (Student.id == ExamRoster.student_id),
            )
            .where(
                ExamRoster.school_id == school_id,
                ExamRoster.exam_version_id == exam.current_version_id,
            )
            .order_by(ExamRoster.roll_number.asc())
        )
    ).all()
    return [
        ExamRosterResponse(
            id=r.id,
            school_id=r.school_id,
            exam_version_id=r.exam_version_id,
            enrolment_id=r.enrolment_id,
            student_id=r.student_id,
            roll_number=r.roll_number,
            display_name=st.display_name if st else None,
            school_record_id=st.school_record_id if st else None,
            attendance_status=r.attendance_status,
            exclusion_reason=r.exclusion_reason,
            updated_by_teacher_id=r.updated_by_teacher_id,
            predecessor_roster_id=r.predecessor_roster_id,
            created_at=r.created_at,
            updated_at=r.updated_at,
        )
        for r, st in rows
    ]


async def update_exam_roster(
    db: AsyncSession,
    *,
    school_id: UUID,
    teacher: Teacher,
    roster_id: UUID,
    payload: ExamRosterPatchRequest,
    request_id: str,
) -> ExamRosterResponse:
    roster = await db.scalar(
        select(ExamRoster).where(
            ExamRoster.school_id == school_id,
            ExamRoster.id == roster_id,
        )
    )
    if roster is None:
        raise AppError(404, "EXAM_ROSTER_NOT_FOUND", "Exam roster entry not found.")

    exam_ver = await db.scalar(
        select(ExamVersion).where(
            ExamVersion.school_id == school_id,
            ExamVersion.id == roster.exam_version_id,
        )
    )
    if exam_ver is None:
        raise AppError(404, "EXAM_VERSION_NOT_FOUND", "Exam version not found.")

    exam = await db.scalar(
        select(Exam).where(
            Exam.school_id == school_id,
            Exam.id == exam_ver.exam_id,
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
    if exam.state == ExamState.CLOSED:
        raise AppError(
            409,
            "EXAM_CLOSED",
            "Cannot modify roster attendance while exam is CLOSED.",
        )

    if payload.attendance_status == AttendanceStatus.EXCLUDED:
        if not (payload.exclusion_reason and payload.exclusion_reason.strip()):
            raise AppError(
                422,
                "EXCLUSION_REASON_REQUIRED",
                "exclusion_reason is required when marking a student EXCLUDED.",
            )
        roster.exclusion_reason = payload.exclusion_reason.strip()
    else:
        roster.exclusion_reason = (
            payload.exclusion_reason.strip() if payload.exclusion_reason else None
        )

    roster.attendance_status = payload.attendance_status
    roster.updated_by_teacher_id = teacher.id
    roster.updated_at = datetime.now(timezone.utc)

    await write_audit_log(
        db,
        school_id=school_id,
        actor_type="TEACHER",
        actor_id=teacher.id,
        action="EXAM_ROSTER_PATCH",
        resource_type="exam_roster",
        resource_id=roster.id,
        reason=roster.exclusion_reason,
        request_id=request_id,
        metadata={
            "exam_id": str(exam.id),
            "attendance_status": roster.attendance_status.value,
        },
    )
    await db.commit()
    await db.refresh(roster)
    st = await db.scalar(
        select(Student).where(
            Student.school_id == school_id,
            Student.id == roster.student_id,
        )
    )
    return ExamRosterResponse(
        id=roster.id,
        school_id=roster.school_id,
        exam_version_id=roster.exam_version_id,
        enrolment_id=roster.enrolment_id,
        student_id=roster.student_id,
        roll_number=roster.roll_number,
        display_name=st.display_name if st else None,
        school_record_id=st.school_record_id if st else None,
        attendance_status=roster.attendance_status,
        exclusion_reason=roster.exclusion_reason,
        updated_by_teacher_id=roster.updated_by_teacher_id,
        predecessor_roster_id=roster.predecessor_roster_id,
        created_at=roster.created_at,
        updated_at=roster.updated_at,
    )


async def reopen_submission(
    db: AsyncSession,
    *,
    school_id: UUID,
    teacher: Teacher,
    submission_id: UUID,
    payload: SubmissionReopenRequest,
    if_match_header: str | None,
    request_id: str,
) -> SubmissionResponse:
    old_sub, exam = await get_submission_with_access(
        db, school_id=school_id, teacher=teacher, submission_id=submission_id
    )
    verify_etag(old_sub.etag, if_match_header, payload.expected_etag)

    reason = payload.reason.strip()
    if not reason:
        raise AppError(422, "REASON_REQUIRED", "A non-empty reopen reason is required.")

    if old_sub.state != SubmissionState.APPROVED:
        raise AppError(
            409,
            "SUBMISSION_NOT_APPROVED",
            "Only APPROVED submissions can be reopened.",
        )

    newer_exists = await db.scalar(
        select(Submission.id)
        .where(
            Submission.school_id == school_id,
            Submission.exam_version_id == old_sub.exam_version_id,
            Submission.exam_roster_id == old_sub.exam_roster_id,
            Submission.attempt_number == old_sub.attempt_number,
            Submission.revision > old_sub.revision,
        )
        .limit(1)
    )
    if newer_exists is not None:
        raise AppError(
            409,
            "REVISION_ALREADY_SUPERSEDED",
            "Cannot reopen an already-superseded submission revision.",
        )

    now = datetime.now(timezone.utc)
    new_sub = Submission(
        school_id=school_id,
        exam_id=old_sub.exam_id,
        exam_version_id=old_sub.exam_version_id,
        exam_roster_id=old_sub.exam_roster_id,
        attempt_number=old_sub.attempt_number,
        revision=old_sub.revision + 1,
        state=SubmissionState.NEEDS_REVIEW,
        capture_mode=old_sub.capture_mode,
        uploaded_by_teacher_id=old_sub.uploaded_by_teacher_id,
        total_awarded_marks=None,
        approved_by_teacher_id=None,
        approved_at=None,
        reopen_reason=reason,
        reopened_by_teacher_id=teacher.id,
        etag=1,
    )
    db.add(new_sub)
    await db.flush()

    # Copy active pages
    old_pages = list(
        (
            await db.scalars(
                select(SubmissionPage)
                .where(
                    SubmissionPage.school_id == school_id,
                    SubmissionPage.submission_id == old_sub.id,
                    SubmissionPage.is_active.is_(True),
                )
                .order_by(SubmissionPage.page_number.asc())
            )
        ).all()
    )
    page_map: dict[UUID, SubmissionPage] = {}
    for pg in old_pages:
        new_pg = SubmissionPage(
            school_id=school_id,
            submission_id=new_sub.id,
            page_number=pg.page_number,
            page_revision=pg.page_revision,
            raw_media_id=pg.raw_media_id,
            clean_media_id=pg.clean_media_id,
            template_alignment_json=pg.template_alignment_json,
            capture_quality_json=pg.capture_quality_json,
            is_active=True,
        )
        db.add(new_pg)
        await db.flush()
        page_map[pg.id] = new_pg

    # Copy answers, spans, revisions, drafts, and decisions
    old_answers = list(
        (
            await db.scalars(
                select(Answer).where(
                    Answer.school_id == school_id,
                    Answer.submission_id == old_sub.id,
                )
            )
        ).all()
    )
    for old_ans in old_answers:
        new_ans = Answer(
            school_id=school_id,
            submission_id=new_sub.id,
            exam_question_id=old_ans.exam_question_id,
            current_revision_num=old_ans.current_revision_num,
            mapping_status=old_ans.mapping_status,
            etag=1,
        )
        db.add(new_ans)
        await db.flush()

        old_spans = list(
            (
                await db.scalars(
                    select(AnswerSpan)
                    .where(
                        AnswerSpan.school_id == school_id,
                        AnswerSpan.answer_id == old_ans.id,
                    )
                    .order_by(AnswerSpan.span_order.asc())
                )
            ).all()
        )
        for sp in old_spans:
            mapped_pg = page_map.get(sp.page_id)
            if mapped_pg is None:
                continue
            db.add(
                AnswerSpan(
                    school_id=school_id,
                    answer_id=new_ans.id,
                    submission_id=new_sub.id,
                    page_id=mapped_pg.id,
                    page_revision=sp.page_revision,
                    span_order=sp.span_order,
                    norm_bbox_json=sp.norm_bbox_json,
                    source=sp.source,
                    is_confirmed=sp.is_confirmed,
                )
            )

        rev_map: dict[UUID, AnswerRevision] = {}
        old_revs = list(
            (
                await db.scalars(
                    select(AnswerRevision)
                    .where(
                        AnswerRevision.school_id == school_id,
                        AnswerRevision.answer_id == old_ans.id,
                    )
                    .order_by(AnswerRevision.revision_num.asc())
                )
            ).all()
        )
        for rev in old_revs:
            new_rev = AnswerRevision(
                school_id=school_id,
                answer_id=new_ans.id,
                revision_num=rev.revision_num,
                linked_ocr_run_id=rev.linked_ocr_run_id,
                transcript_text=rev.transcript_text,
                editor_teacher_id=rev.editor_teacher_id,
                edit_reason=rev.edit_reason,
            )
            db.add(new_rev)
            await db.flush()
            rev_map[rev.id] = new_rev

        draft_map: dict[UUID, GradeDraft] = {}
        old_drafts = list(
            (
                await db.scalars(
                    select(GradeDraft)
                    .where(
                        GradeDraft.school_id == school_id,
                        GradeDraft.answer_id == old_ans.id,
                    )
                    .order_by(GradeDraft.created_at.asc())
                )
            ).all()
        )
        for dr in old_drafts:
            mapped_rev = rev_map.get(dr.answer_revision_id)
            if mapped_rev is None:
                continue
            new_dr = GradeDraft(
                school_id=school_id,
                answer_id=new_ans.id,
                answer_revision_id=mapped_rev.id,
                answer_key_id=dr.answer_key_id,
                model_id=dr.model_id,
                prompt_version=dr.prompt_version,
                criteria_json=dr.criteria_json,
                raw_total=dr.raw_total,
                ai_confidence=dr.ai_confidence,
                warnings_json=dr.warnings_json,
                validation_status=dr.validation_status,
                rejection_reasons_json=dr.rejection_reasons_json,
                is_stale=dr.is_stale,
            )
            db.add(new_dr)
            await db.flush()
            draft_map[dr.id] = new_dr
            if old_ans.current_draft_id == dr.id:
                new_ans.current_draft_id = new_dr.id

        old_decs = list(
            (
                await db.scalars(
                    select(GradeDecision)
                    .where(
                        GradeDecision.school_id == school_id,
                        GradeDecision.answer_id == old_ans.id,
                    )
                    .order_by(GradeDecision.created_at.asc())
                )
            ).all()
        )
        for dec in old_decs:
            mapped_rev = rev_map.get(dec.answer_revision_id)
            if mapped_rev is None:
                continue
            mapped_dr = (
                draft_map.get(dec.optional_draft_id) if dec.optional_draft_id else None
            )
            new_dec = GradeDecision(
                school_id=school_id,
                answer_id=new_ans.id,
                answer_revision_id=mapped_rev.id,
                optional_draft_id=mapped_dr.id if mapped_dr else None,
                is_counted=dec.is_counted,
                criterion_marks_json=dec.criterion_marks_json,
                total_marks=dec.total_marks,
                override_reason=dec.override_reason,
                reviewer_teacher_id=dec.reviewer_teacher_id,
                decided_at=dec.decided_at,
                is_current=dec.is_current,
            )
            db.add(new_dec)
            await db.flush()
            if dec.is_current and old_ans.current_decision_id == dec.id:
                new_ans.current_decision_id = new_dec.id

    if exam.state == ExamState.CLOSED:
        exam.state = ExamState.MARKING
        exam.etag += 1
        exam.updated_at = now

    await write_audit_log(
        db,
        school_id=school_id,
        actor_type="TEACHER",
        actor_id=teacher.id,
        action="SUBMISSION_REOPEN",
        resource_type="submissions",
        resource_id=new_sub.id,
        revision=new_sub.revision,
        reason=reason,
        request_id=request_id,
        metadata={
            "previous_submission_id": str(old_sub.id),
            "previous_revision": old_sub.revision,
            "exam_state": exam.state.value,
        },
    )
    await db.commit()
    await db.refresh(new_sub)
    return _to_submission_response(new_sub)


def register_handlers() -> None:
    """Register GRADE_ANSWER worker handler idempotently."""
    global _GRADING_HANDLERS_REGISTERED
    if _GRADING_HANDLERS_REGISTERED:
        return
    register_job_result_handler(TaskKind.GRADE_ANSWER, _handle_grade_answer_result)
    _GRADING_HANDLERS_REGISTERED = True
