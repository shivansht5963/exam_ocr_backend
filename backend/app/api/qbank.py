"""Milestone 6 Question Banks API routes (feature-flagged by ENABLE_QUESTION_BANKS)."""

from __future__ import annotations

from uuid import UUID

from fastapi import APIRouter, Body, Depends, Query, Response, status
from fastapi.responses import JSONResponse
from sqlalchemy.ext.asyncio import AsyncSession

from backend.app.api.deps import (
    Principal,
    get_current_principal,
    get_db,
    get_request_id,
)
from backend.app.config import Settings, get_settings
from backend.app.core.concurrency import format_etag
from backend.app.core.flags import require_feature
from backend.app.schemas.common import CursorPage
from backend.app.schemas.qbank import (
    ExamImportQuestionsRequest,
    ExamImportQuestionsResponse,
    GenerateKeyRequest,
    GenerateKeyResponse,
    QuestionBankAnalyzeRequest,
    QuestionBankAnalyzeResponse,
    QuestionBankCreateRequest,
    QuestionBankDetailResponse,
    QuestionBankSaveRequest,
    QuestionBankSaveResponse,
    QuestionBankSummaryResponse,
)
from backend.app.services.qbank_service import (
    analyze_question_bank,
    create_question_bank,
    generate_answer_key,
    get_question_bank_detail,
    import_questions_to_exam,
    list_question_banks,
    save_question_bank,
)

router = APIRouter(
    tags=["qbank"],
    dependencies=[Depends(require_feature("ENABLE_QUESTION_BANKS"))],
)


@router.get("/question-banks", response_model=CursorPage[QuestionBankSummaryResponse])
async def list_question_banks_route(
    subject_id: UUID | None = Query(default=None),
    is_saved: bool | None = Query(default=None),
    status_filter: str | None = Query(default=None, alias="status"),
    cursor: str | None = Query(default=None),
    limit: int = Query(default=50, ge=1, le=200),
    principal: Principal = Depends(get_current_principal),
    db: AsyncSession = Depends(get_db),
) -> CursorPage[QuestionBankSummaryResponse]:
    return await list_question_banks(
        db,
        school_id=principal.school_id,
        teacher=principal.teacher,
        subject_id=subject_id,
        is_saved=is_saved,
        status=status_filter,
        cursor=cursor,
        limit=limit,
    )


@router.post(
    "/question-banks",
    response_model=QuestionBankDetailResponse,
    status_code=status.HTTP_201_CREATED,
)
async def create_question_bank_route(
    payload: QuestionBankCreateRequest,
    principal: Principal = Depends(get_current_principal),
    db: AsyncSession = Depends(get_db),
    request_id: str = Depends(get_request_id),
) -> QuestionBankDetailResponse:
    return await create_question_bank(
        db,
        school_id=principal.school_id,
        teacher=principal.teacher,
        payload=payload,
        request_id=request_id,
    )


@router.post(
    "/question-banks/{bank_id}/analyze",
    response_model=QuestionBankAnalyzeResponse,
    status_code=status.HTTP_202_ACCEPTED,
)
async def analyze_question_bank_route(
    bank_id: UUID,
    payload: QuestionBankAnalyzeRequest | None = Body(default=None),
    principal: Principal = Depends(get_current_principal),
    db: AsyncSession = Depends(get_db),
    settings: Settings = Depends(get_settings),
    request_id: str = Depends(get_request_id),
) -> QuestionBankAnalyzeResponse:
    return await analyze_question_bank(
        db,
        school_id=principal.school_id,
        teacher=principal.teacher,
        bank_id=bank_id,
        use_cloud_ai=payload.use_cloud_ai if payload else True,
        settings=settings,
        request_id=request_id,
    )


@router.get("/question-banks/{bank_id}", response_model=QuestionBankDetailResponse)
async def get_question_bank_route(
    bank_id: UUID,
    principal: Principal = Depends(get_current_principal),
    db: AsyncSession = Depends(get_db),
) -> QuestionBankDetailResponse:
    return await get_question_bank_detail(
        db,
        school_id=principal.school_id,
        teacher=principal.teacher,
        bank_id=bank_id,
    )


@router.post("/question-banks/{bank_id}/save", response_model=QuestionBankSaveResponse)
async def save_question_bank_route(
    bank_id: UUID,
    payload: QuestionBankSaveRequest | None = Body(default=None),
    principal: Principal = Depends(get_current_principal),
    db: AsyncSession = Depends(get_db),
    request_id: str = Depends(get_request_id),
) -> QuestionBankSaveResponse:
    return await save_question_bank(
        db,
        school_id=principal.school_id,
        teacher=principal.teacher,
        bank_id=bank_id,
        payload=payload or QuestionBankSaveRequest(),
        request_id=request_id,
    )


@router.post(
    "/exams/{exam_id}/import-questions",
    response_model=ExamImportQuestionsResponse,
    status_code=status.HTTP_201_CREATED,
)
async def import_questions_to_exam_route(
    exam_id: UUID,
    payload: ExamImportQuestionsRequest,
    response: Response,
    principal: Principal = Depends(get_current_principal),
    db: AsyncSession = Depends(get_db),
    request_id: str = Depends(get_request_id),
) -> ExamImportQuestionsResponse:
    etag, result = await import_questions_to_exam(
        db,
        school_id=principal.school_id,
        teacher=principal.teacher,
        exam_id=exam_id,
        payload=payload,
        request_id=request_id,
    )
    response.headers["ETag"] = format_etag(etag)
    return result


@router.post("/questions/{question_id}/generate-key", response_model=GenerateKeyResponse)
async def generate_question_key_route(
    question_id: UUID,
    payload: GenerateKeyRequest | None = Body(default=None),
    principal: Principal = Depends(get_current_principal),
    db: AsyncSession = Depends(get_db),
    settings: Settings = Depends(get_settings),
    request_id: str = Depends(get_request_id),
) -> JSONResponse:
    http_status, result = await generate_answer_key(
        db,
        school_id=principal.school_id,
        teacher=principal.teacher,
        question_id=question_id,
        use_cloud_ai=payload.use_cloud_ai if payload else True,
        settings=settings,
        request_id=request_id,
    )
    return JSONResponse(status_code=http_status, content=result.model_dump(mode="json"))
