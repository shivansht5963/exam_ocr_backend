"""Submission creation, listing, page attachment, processing, detail, span/text edits, and manual takeover routes."""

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
    get_storage,
)
from backend.app.config import Settings, get_settings
from backend.app.core.concurrency import format_etag
from backend.app.schemas.common import CursorPage
from backend.app.schemas.submissions import (
    AnswerDetailResponse,
    AnswerSpansPatchRequest,
    AnswerTextPatchRequest,
    InboxResponse,
    ManualTakeoverRequest,
    ManualTakeoverResponse,
    SubmissionCreateRequest,
    SubmissionDetailResponse,
    SubmissionPageResponse,
    SubmissionPagesAttachRequest,
    SubmissionProcessRequest,
    SubmissionProcessResponse,
    SubmissionResponse,
)
from backend.app.services.idempotency_service import (
    check_idempotency,
    compute_request_sha256,
    save_idempotency,
)
from backend.app.services.storage_service import StorageBackend
from backend.app.services.submission_service import (
    attach_submission_pages,
    create_submission,
    get_submission_detail,
    list_inbox,
    list_submissions,
    manual_takeover,
    patch_answer_spans,
    patch_answer_text,
    process_submission,
)
from shared.schemas import SubmissionState

router = APIRouter(tags=["submissions"])


@router.post(
    "/exams/{exam_id}/submissions",
    response_model=SubmissionResponse,
    status_code=status.HTTP_201_CREATED,
)
async def create_submission_route(
    exam_id: UUID,
    payload: SubmissionCreateRequest,
    principal: Principal = Depends(get_current_principal),
    db: AsyncSession = Depends(get_db),
    idempotency_key: str | None = Depends(get_idempotency_key),
    request_id: str = Depends(get_request_id),
) -> JSONResponse:
    route = f"POST /v1/exams/{exam_id}/submissions"
    req_hash = compute_request_sha256(
        {"exam_id": str(exam_id), **payload.model_dump(mode="json")}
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
        headers = {}
        if isinstance(cached[1], dict) and "etag" in cached[1]:
            headers["ETag"] = format_etag(int(cached[1]["etag"]))
        return JSONResponse(status_code=cached[0], content=cached[1], headers=headers)

    sub = await create_submission(
        db,
        school_id=principal.school_id,
        teacher=principal.teacher,
        exam_id=exam_id,
        payload=payload,
        request_id=request_id,
        commit=False,
    )
    body = sub.model_dump(mode="json")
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
        headers={"ETag": format_etag(sub.etag)},
    )


@router.get("/exams/{exam_id}/submissions", response_model=CursorPage[SubmissionResponse])
async def list_submissions_route(
    exam_id: UUID,
    state: SubmissionState | None = Query(default=None),
    cursor: str | None = Query(default=None),
    limit: int = Query(default=50, ge=1, le=200),
    principal: Principal = Depends(get_current_principal),
    db: AsyncSession = Depends(get_db),
) -> CursorPage[SubmissionResponse]:
    return await list_submissions(
        db,
        school_id=principal.school_id,
        teacher=principal.teacher,
        exam_id=exam_id,
        state=state,
        cursor=cursor,
        limit=limit,
    )


@router.get("/inbox", response_model=InboxResponse)
async def get_inbox_route(
    exam_id: UUID | None = Query(default=None),
    state: SubmissionState | None = Query(default=None),
    cursor: str | None = Query(default=None),
    limit: int = Query(default=50, ge=1, le=200),
    principal: Principal = Depends(get_current_principal),
    db: AsyncSession = Depends(get_db),
    settings: Settings = Depends(get_settings),
) -> InboxResponse:
    return await list_inbox(
        db,
        school_id=principal.school_id,
        teacher=principal.teacher,
        exam_id=exam_id,
        state=state,
        cursor=cursor,
        limit=limit,
        settings=settings,
    )


@router.put("/submissions/{submission_id}/pages", response_model=list[SubmissionPageResponse])
async def attach_submission_pages_route(
    submission_id: UUID,
    payload: SubmissionPagesAttachRequest,
    principal: Principal = Depends(get_current_principal),
    db: AsyncSession = Depends(get_db),
    storage: StorageBackend = Depends(get_storage),
    settings: Settings = Depends(get_settings),
    request_id: str = Depends(get_request_id),
) -> list[SubmissionPageResponse]:
    return await attach_submission_pages(
        db,
        storage,
        school_id=principal.school_id,
        teacher=principal.teacher,
        submission_id=submission_id,
        payload=payload,
        settings=settings,
        request_id=request_id,
    )


@router.post(
    "/submissions/{submission_id}/process",
    response_model=SubmissionProcessResponse,
    status_code=status.HTTP_202_ACCEPTED,
)
async def process_submission_route(
    submission_id: UUID,
    payload: SubmissionProcessRequest | None = Body(default=None),
    principal: Principal = Depends(get_current_principal),
    db: AsyncSession = Depends(get_db),
    idempotency_key: str | None = Depends(get_idempotency_key),
    request_id: str = Depends(get_request_id),
) -> JSONResponse:
    route = f"POST /v1/submissions/{submission_id}/process"
    req_hash = compute_request_sha256(
        {
            "submission_id": str(submission_id),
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

    res = await process_submission(
        db,
        school_id=principal.school_id,
        teacher=principal.teacher,
        submission_id=submission_id,
        ocr_texts=payload.ocr_texts if payload else None,
        request_id=request_id,
        commit=False,
    )
    body = res.model_dump(mode="json")
    status_code, saved_body = await save_idempotency(
        db,
        school_id=principal.school_id,
        caller_id=principal.teacher_id,
        route=route,
        idempotency_key=idempotency_key,
        request_sha256=req_hash,
        status_code=status.HTTP_202_ACCEPTED,
        response_json=body,
    )
    await db.commit()
    return JSONResponse(status_code=status_code, content=saved_body)


@router.get("/submissions/{submission_id}", response_model=SubmissionDetailResponse)
async def get_submission_detail_route(
    submission_id: UUID,
    response: Response,
    principal: Principal = Depends(get_current_principal),
    db: AsyncSession = Depends(get_db),
    storage: StorageBackend = Depends(get_storage),
    settings: Settings = Depends(get_settings),
) -> SubmissionDetailResponse:
    detail = await get_submission_detail(
        db,
        storage,
        school_id=principal.school_id,
        teacher=principal.teacher,
        submission_id=submission_id,
        settings=settings,
    )
    response.headers["ETag"] = format_etag(detail.etag)
    return detail


@router.patch("/answers/{answer_id}/spans", response_model=AnswerDetailResponse)
async def patch_answer_spans_route(
    answer_id: UUID,
    payload: AnswerSpansPatchRequest,
    response: Response,
    if_match: str | None = Header(default=None, alias="If-Match"),
    principal: Principal = Depends(get_current_principal),
    db: AsyncSession = Depends(get_db),
    request_id: str = Depends(get_request_id),
) -> AnswerDetailResponse:
    detail = await patch_answer_spans(
        db,
        school_id=principal.school_id,
        teacher=principal.teacher,
        answer_id=answer_id,
        payload=payload,
        if_match_header=if_match,
        request_id=request_id,
    )
    response.headers["ETag"] = format_etag(detail.etag)
    return detail


@router.patch("/answers/{answer_id}/text", response_model=AnswerDetailResponse)
async def patch_answer_text_route(
    answer_id: UUID,
    payload: AnswerTextPatchRequest,
    response: Response,
    if_match: str | None = Header(default=None, alias="If-Match"),
    principal: Principal = Depends(get_current_principal),
    db: AsyncSession = Depends(get_db),
    request_id: str = Depends(get_request_id),
) -> AnswerDetailResponse:
    detail = await patch_answer_text(
        db,
        school_id=principal.school_id,
        teacher=principal.teacher,
        answer_id=answer_id,
        payload=payload,
        if_match_header=if_match,
        request_id=request_id,
    )
    response.headers["ETag"] = format_etag(detail.etag)
    return detail


@router.post("/submissions/{submission_id}/manual", response_model=ManualTakeoverResponse)
async def manual_takeover_route(
    submission_id: UUID,
    response: Response,
    payload: ManualTakeoverRequest | None = Body(default=None),
    principal: Principal = Depends(get_current_principal),
    db: AsyncSession = Depends(get_db),
    request_id: str = Depends(get_request_id),
) -> ManualTakeoverResponse:
    res = await manual_takeover(
        db,
        school_id=principal.school_id,
        teacher=principal.teacher,
        submission_id=submission_id,
        reason=payload.reason if payload else None,
        request_id=request_id,
    )
    response.headers["ETag"] = format_etag(res.etag)
    return res
