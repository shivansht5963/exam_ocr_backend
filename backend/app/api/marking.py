"""AI/worker grading trigger, teacher rubric decision, submission approval, roster attendance, reopen, and result release/CSV routes."""

from __future__ import annotations

from uuid import UUID

from fastapi import APIRouter, Body, Depends, Header, Query, Response, status
from fastapi.responses import JSONResponse
from sqlalchemy.ext.asyncio import AsyncSession

from backend.app.api.deps import (
    Principal,
    get_current_principal,
    get_db,
    get_idempotency_key,
    get_request_id,
)
from backend.app.config import Settings, get_settings
from backend.app.core.concurrency import format_etag
from backend.app.schemas.submissions import (
    AnswerDecisionPutRequest,
    AnswerGradeRequest,
    AnswerGradeResponse,
    ExamRosterPatchRequest,
    ExamRosterResponse,
    GradeDecisionResponse,
    ResultReleaseResponse,
    ResultsPublishRequest,
    SubmissionApproveRequest,
    SubmissionReopenRequest,
    SubmissionResponse,
)
from backend.app.services.export_service import (
    export_results_csv,
    get_release_detail,
    publish_exam_results,
)
from backend.app.services.grading_service import (
    approve_submission,
    grade_answer,
    list_exam_roster,
    put_answer_decision,
    reopen_submission,
    update_exam_roster,
)
from backend.app.services.idempotency_service import (
    check_idempotency,
    compute_request_sha256,
    save_idempotency,
)

router = APIRouter(tags=["marking"])


@router.post("/answers/{answer_id}/grade", response_model=AnswerGradeResponse)
async def grade_answer_route(
    answer_id: UUID,
    payload: AnswerGradeRequest | None = Body(default=None),
    principal: Principal = Depends(get_current_principal),
    db: AsyncSession = Depends(get_db),
    settings: Settings = Depends(get_settings),
    request_id: str = Depends(get_request_id),
) -> JSONResponse:
    http_status, res = await grade_answer(
        db,
        school_id=principal.school_id,
        teacher=principal.teacher,
        answer_id=answer_id,
        force_worker=payload.force_worker if payload else False,
        settings=settings,
        request_id=request_id,
    )
    return JSONResponse(status_code=http_status, content=res.model_dump(mode="json"))


@router.put("/answers/{answer_id}/decision", response_model=GradeDecisionResponse)
async def put_answer_decision_route(
    answer_id: UUID,
    payload: AnswerDecisionPutRequest,
    response: Response,
    if_match: str | None = Header(default=None, alias="If-Match"),
    principal: Principal = Depends(get_current_principal),
    db: AsyncSession = Depends(get_db),
    request_id: str = Depends(get_request_id),
) -> GradeDecisionResponse:
    new_etag, dec = await put_answer_decision(
        db,
        school_id=principal.school_id,
        teacher=principal.teacher,
        answer_id=answer_id,
        payload=payload,
        if_match_header=if_match,
        request_id=request_id,
    )
    response.headers["ETag"] = format_etag(new_etag)
    return dec


@router.post("/submissions/{submission_id}/approve", response_model=SubmissionResponse)
async def approve_submission_route(
    submission_id: UUID,
    response: Response,
    payload: SubmissionApproveRequest | None = Body(default=None),
    if_match: str | None = Header(default=None, alias="If-Match"),
    principal: Principal = Depends(get_current_principal),
    db: AsyncSession = Depends(get_db),
    request_id: str = Depends(get_request_id),
) -> SubmissionResponse:
    sub = await approve_submission(
        db,
        school_id=principal.school_id,
        teacher=principal.teacher,
        submission_id=submission_id,
        expected_etag=payload.expected_etag if payload else None,
        if_match_header=if_match,
        request_id=request_id,
    )
    response.headers["ETag"] = format_etag(sub.etag)
    return sub


@router.get("/exams/{exam_id}/roster", response_model=list[ExamRosterResponse])
async def list_exam_roster_route(
    exam_id: UUID,
    principal: Principal = Depends(get_current_principal),
    db: AsyncSession = Depends(get_db),
) -> list[ExamRosterResponse]:
    return await list_exam_roster(
        db,
        school_id=principal.school_id,
        teacher=principal.teacher,
        exam_id=exam_id,
    )


@router.patch("/exam-roster/{roster_id}", response_model=ExamRosterResponse)
async def update_exam_roster_route(
    roster_id: UUID,
    payload: ExamRosterPatchRequest,
    principal: Principal = Depends(get_current_principal),
    db: AsyncSession = Depends(get_db),
    request_id: str = Depends(get_request_id),
) -> ExamRosterResponse:
    return await update_exam_roster(
        db,
        school_id=principal.school_id,
        teacher=principal.teacher,
        roster_id=roster_id,
        payload=payload,
        request_id=request_id,
    )


@router.post(
    "/submissions/{submission_id}/reopen",
    response_model=SubmissionResponse,
    status_code=status.HTTP_201_CREATED,
)
async def reopen_submission_route(
    submission_id: UUID,
    payload: SubmissionReopenRequest,
    response: Response,
    if_match: str | None = Header(default=None, alias="If-Match"),
    principal: Principal = Depends(get_current_principal),
    db: AsyncSession = Depends(get_db),
    request_id: str = Depends(get_request_id),
) -> SubmissionResponse:
    sub = await reopen_submission(
        db,
        school_id=principal.school_id,
        teacher=principal.teacher,
        submission_id=submission_id,
        payload=payload,
        if_match_header=if_match,
        request_id=request_id,
    )
    response.headers["ETag"] = format_etag(sub.etag)
    return sub


@router.post(
    "/exams/{exam_id}/results/publish",
    response_model=ResultReleaseResponse,
    status_code=status.HTTP_201_CREATED,
)
async def publish_exam_results_route(
    exam_id: UUID,
    payload: ResultsPublishRequest | None = Body(default=None),
    if_match: str | None = Header(default=None, alias="If-Match"),
    principal: Principal = Depends(get_current_principal),
    db: AsyncSession = Depends(get_db),
    idempotency_key: str | None = Depends(get_idempotency_key),
    request_id: str = Depends(get_request_id),
) -> JSONResponse:
    route = f"POST /v1/exams/{exam_id}/results/publish"
    req_hash = compute_request_sha256(
        {
            "exam_id": str(exam_id),
            "body": payload.model_dump(mode="json") if payload else {},
        }
    )
    cached = await check_idempotency(
        db,
        school_id=principal.school_id,
        caller_id=principal.teacher_id,
        route=route,
        idempotency_key=idempotency_key,
        request_sha256=req_hash,
    )
    if cached is not None:
        return JSONResponse(status_code=cached[0], content=cached[1])

    exam_etag, release = await publish_exam_results(
        db,
        school_id=principal.school_id,
        teacher=principal.teacher,
        exam_id=exam_id,
        expected_etag=payload.expected_etag if payload else None,
        if_match_header=if_match,
        request_id=request_id,
        commit=False,
    )
    body = release.model_dump(mode="json")
    status_code, saved_body = await save_idempotency(
        db,
        school_id=principal.school_id,
        caller_id=principal.teacher_id,
        route=route,
        idempotency_key=idempotency_key,
        request_sha256=req_hash,
        status_code=status.HTTP_201_CREATED,
        response_json=body,
    )
    await db.commit()
    return JSONResponse(
        status_code=status_code,
        content=saved_body,
        headers={"ETag": format_etag(exam_etag)},
    )


@router.get("/exams/{exam_id}/results", response_model=ResultReleaseResponse)
async def get_exam_results_route(
    exam_id: UUID,
    response: Response,
    release_revision: int | None = Query(default=None, ge=1),
    principal: Principal = Depends(get_current_principal),
    db: AsyncSession = Depends(get_db),
) -> ResultReleaseResponse:
    exam_etag, release = await get_release_detail(
        db,
        school_id=principal.school_id,
        teacher=principal.teacher,
        exam_id=exam_id,
        release_revision=release_revision,
    )
    response.headers["ETag"] = format_etag(exam_etag)
    return release


@router.get("/exams/{exam_id}/results.csv")
async def export_exam_results_csv_route(
    exam_id: UUID,
    release_revision: int | None = Query(default=None, ge=1),
    principal: Principal = Depends(get_current_principal),
    db: AsyncSession = Depends(get_db),
) -> Response:
    csv_text, filename, exam_etag = await export_results_csv(
        db,
        school_id=principal.school_id,
        teacher=principal.teacher,
        exam_id=exam_id,
        release_revision=release_revision,
    )
    return Response(
        content=csv_text,
        media_type="text/csv; charset=utf-8",
        headers={
            "Content-Disposition": f'attachment; filename="{filename}"',
            "ETag": format_etag(exam_etag),
        },
    )
