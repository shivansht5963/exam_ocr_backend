"""Exam CRUD, question editing, answer key approval, publish snapshot freeze, and print routes."""

from __future__ import annotations

from typing import Literal
from uuid import UUID

from fastapi import APIRouter, Body, Depends, Header, Query, Response, status
from fastapi.responses import JSONResponse
from sqlalchemy.ext.asyncio import AsyncSession

from backend.app.api.deps import (
    Principal,
    get_current_principal,
    get_db,
    get_request_id,
    get_storage,
)
from backend.app.core.concurrency import format_etag
from backend.app.schemas.common import CursorPage
from backend.app.schemas.exams import (
    AnswerKeyPutRequest,
    AnswerKeyResponse,
    ExamCreateRequest,
    ExamDetailResponse,
    ExamPatchRequest,
    ExamPublishRequest,
    ExamPublishResponse,
    ExamQuestionCreateRequest,
    ExamQuestionDeleteResponse,
    ExamQuestionResponse,
    ExamResponse,
    QuestionPatchRequest,
    QuestionPatchResponse,
)
from backend.app.services.exam_service import (
    add_exam_question,
    approve_answer_key,
    create_exam,
    delete_exam_question,
    get_exam_detail,
    get_exam_print_output,
    list_exams,
    patch_exam,
    patch_question,
    publish_exam,
    put_question_answer_key,
)
from backend.app.services.storage_service import StorageBackend
from shared.schemas import ExamState

router = APIRouter(tags=["exams"])


@router.get("/exams", response_model=CursorPage[ExamResponse])
async def get_exams(
    class_id: UUID | None = Query(default=None),
    subject_id: UUID | None = Query(default=None),
    state: ExamState | None = Query(default=None),
    cursor: str | None = Query(default=None),
    limit: int = Query(default=50, ge=1, le=200),
    principal: Principal = Depends(get_current_principal),
    db: AsyncSession = Depends(get_db),
) -> CursorPage[ExamResponse]:
    return await list_exams(
        db,
        school_id=principal.school_id,
        teacher=principal.teacher,
        class_id=class_id,
        subject_id=subject_id,
        state=state,
        cursor=cursor,
        limit=limit,
    )


@router.post("/exams", response_model=ExamResponse, status_code=status.HTTP_201_CREATED)
async def create_exam_route(
    payload: ExamCreateRequest,
    response: Response,
    principal: Principal = Depends(get_current_principal),
    db: AsyncSession = Depends(get_db),
    request_id: str = Depends(get_request_id),
) -> ExamResponse:
    exam = await create_exam(
        db,
        school_id=principal.school_id,
        teacher=principal.teacher,
        payload=payload,
        request_id=request_id,
    )
    response.headers["ETag"] = format_etag(exam.etag)
    return exam


@router.get("/exams/{exam_id}", response_model=ExamDetailResponse)
async def get_exam_route(
    exam_id: UUID,
    response: Response,
    principal: Principal = Depends(get_current_principal),
    db: AsyncSession = Depends(get_db),
) -> ExamDetailResponse:
    detail = await get_exam_detail(
        db,
        school_id=principal.school_id,
        teacher=principal.teacher,
        exam_id=exam_id,
    )
    response.headers["ETag"] = format_etag(detail.etag)
    return detail


@router.patch("/exams/{exam_id}", response_model=ExamDetailResponse)
async def patch_exam_route(
    exam_id: UUID,
    payload: ExamPatchRequest,
    response: Response,
    if_match: str | None = Header(default=None, alias="If-Match"),
    principal: Principal = Depends(get_current_principal),
    db: AsyncSession = Depends(get_db),
    request_id: str = Depends(get_request_id),
) -> ExamDetailResponse:
    detail = await patch_exam(
        db,
        school_id=principal.school_id,
        teacher=principal.teacher,
        exam_id=exam_id,
        payload=payload,
        if_match_header=if_match,
        request_id=request_id,
    )
    response.headers["ETag"] = format_etag(detail.etag)
    return detail


@router.post(
    "/exams/{exam_id}/questions",
    response_model=ExamQuestionResponse,
    status_code=status.HTTP_201_CREATED,
)
async def add_exam_question_route(
    exam_id: UUID,
    payload: ExamQuestionCreateRequest,
    response: Response,
    if_match: str | None = Header(default=None, alias="If-Match"),
    principal: Principal = Depends(get_current_principal),
    db: AsyncSession = Depends(get_db),
    request_id: str = Depends(get_request_id),
) -> ExamQuestionResponse:
    etag, eq = await add_exam_question(
        db,
        school_id=principal.school_id,
        teacher=principal.teacher,
        exam_id=exam_id,
        payload=payload,
        if_match_header=if_match,
        request_id=request_id,
    )
    response.headers["ETag"] = format_etag(etag)
    return eq


@router.delete(
    "/exams/{exam_id}/questions/{exam_question_id}",
    response_model=ExamQuestionDeleteResponse,
)
async def delete_exam_question_route(
    exam_id: UUID,
    exam_question_id: UUID,
    response: Response,
    if_match: str | None = Header(default=None, alias="If-Match"),
    principal: Principal = Depends(get_current_principal),
    db: AsyncSession = Depends(get_db),
    request_id: str = Depends(get_request_id),
) -> ExamQuestionDeleteResponse:
    etag, res = await delete_exam_question(
        db,
        school_id=principal.school_id,
        teacher=principal.teacher,
        exam_id=exam_id,
        exam_question_id=exam_question_id,
        if_match_header=if_match,
        request_id=request_id,
    )
    response.headers["ETag"] = format_etag(etag)
    return res


@router.patch("/questions/{question_id}", response_model=QuestionPatchResponse)
async def patch_question_route(
    question_id: UUID,
    payload: QuestionPatchRequest,
    principal: Principal = Depends(get_current_principal),
    db: AsyncSession = Depends(get_db),
    request_id: str = Depends(get_request_id),
) -> QuestionPatchResponse:
    return await patch_question(
        db,
        school_id=principal.school_id,
        teacher=principal.teacher,
        question_id=question_id,
        payload=payload,
        request_id=request_id,
    )


@router.put(
    "/questions/{question_id}/answer-key",
    response_model=AnswerKeyResponse,
    status_code=status.HTTP_201_CREATED,
)
async def put_question_answer_key_route(
    question_id: UUID,
    payload: AnswerKeyPutRequest,
    principal: Principal = Depends(get_current_principal),
    db: AsyncSession = Depends(get_db),
    request_id: str = Depends(get_request_id),
) -> AnswerKeyResponse:
    return await put_question_answer_key(
        db,
        school_id=principal.school_id,
        teacher=principal.teacher,
        question_id=question_id,
        payload=payload,
        request_id=request_id,
    )


@router.post("/answer-keys/{answer_key_id}/approve", response_model=AnswerKeyResponse)
async def approve_answer_key_route(
    answer_key_id: UUID,
    principal: Principal = Depends(get_current_principal),
    db: AsyncSession = Depends(get_db),
    request_id: str = Depends(get_request_id),
) -> AnswerKeyResponse:
    return await approve_answer_key(
        db,
        school_id=principal.school_id,
        teacher=principal.teacher,
        answer_key_id=answer_key_id,
        request_id=request_id,
    )


@router.post("/exams/{exam_id}/publish", response_model=ExamPublishResponse)
async def publish_exam_route(
    exam_id: UUID,
    response: Response,
    payload: ExamPublishRequest | None = Body(default=None),
    if_match: str | None = Header(default=None, alias="If-Match"),
    principal: Principal = Depends(get_current_principal),
    db: AsyncSession = Depends(get_db),
    storage: StorageBackend = Depends(get_storage),
    request_id: str = Depends(get_request_id),
) -> ExamPublishResponse:
    res = await publish_exam(
        db,
        storage,
        school_id=principal.school_id,
        teacher=principal.teacher,
        exam_id=exam_id,
        payload=payload,
        if_match_header=if_match,
        request_id=request_id,
    )
    response.headers["ETag"] = format_etag(res.exam.etag)
    return res


@router.get("/exams/{exam_id}/print", response_model=None)
async def print_exam_route(
    exam_id: UUID,
    variant: Literal["student", "teacher_key"] = Query(default="student"),
    output_format: Literal["pdf", "json"] = Query(default="pdf", alias="format"),
    principal: Principal = Depends(get_current_principal),
    db: AsyncSession = Depends(get_db),
    storage: StorageBackend = Depends(get_storage),
) -> Response:
    etag, result = await get_exam_print_output(
        db,
        storage,
        school_id=principal.school_id,
        teacher=principal.teacher,
        exam_id=exam_id,
        variant=variant,
        output_format=output_format,
    )
    if output_format == "json":
        return JSONResponse(
            status_code=status.HTTP_200_OK,
            content=result.model_dump(mode="json"),  # type: ignore[union-attr]
            headers={"ETag": format_etag(etag)},
        )

    pdf_bytes, filename = result  # type: ignore[misc]
    return Response(
        content=pdf_bytes,
        media_type="application/pdf",
        headers={
            "Content-Disposition": f'inline; filename="{filename}"',
            "ETag": format_etag(etag),
        },
    )
