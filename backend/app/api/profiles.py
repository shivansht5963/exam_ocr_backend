"""Milestone 7 Handwriting Profiles & Research Exports API routes (feature-flagged by ENABLE_HANDWRITING_PROFILES)."""

from __future__ import annotations

from typing import Literal
from uuid import UUID

from fastapi import APIRouter, Depends, Query, Response, status
from fastapi.responses import JSONResponse
from sqlalchemy.ext.asyncio import AsyncSession

from backend.app.api.deps import (
    Principal,
    get_current_principal,
    get_db,
    get_request_id,
    get_storage,
)
from backend.app.config import Settings, get_settings
from backend.app.core.flags import require_feature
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
from backend.app.services.profile_service import (
    attach_capture_sheet,
    create_character_sample,
    create_research_export,
    create_writing_sample,
    generate_grid_template_pdf,
    get_student_profile,
    list_character_samples,
    list_writing_samples,
    patch_character_sample,
    verify_writing_sample,
)
from backend.app.services.storage_service import StorageBackend

router = APIRouter(
    tags=["profiles"],
    dependencies=[Depends(require_feature("ENABLE_HANDWRITING_PROFILES"))],
)


@router.get("/students/{student_id}/grid-template", response_model=None)
async def get_student_grid_template_route(
    student_id: UUID,
    output_format: Literal["pdf", "json"] = Query(default="pdf", alias="format"),
    principal: Principal = Depends(get_current_principal),
    db: AsyncSession = Depends(get_db),
    request_id: str = Depends(get_request_id),
) -> Response:
    pdf_bytes, sheet = await generate_grid_template_pdf(
        db,
        school_id=principal.school_id,
        teacher=principal.teacher,
        student_id=student_id,
        request_id=request_id,
    )
    if output_format == "json":
        return JSONResponse(
            status_code=status.HTTP_200_OK,
            content={
                "capture_sheet_id": str(sheet.id),
                "sheet_code": sheet.sheet_code,
                "template_version": sheet.template_version,
                "status": sheet.status,
                "alignment_json": sheet.alignment_json,
            },
            headers={
                "X-Sheet-Code": sheet.sheet_code,
                "X-Capture-Sheet-Id": str(sheet.id),
                "X-Template-Version": sheet.template_version,
            },
        )
    return Response(
        content=pdf_bytes,
        media_type="application/pdf",
        headers={
            "Content-Disposition": f'inline; filename="{sheet.sheet_code}.pdf"',
            "X-Sheet-Code": sheet.sheet_code,
            "X-Capture-Sheet-Id": str(sheet.id),
            "X-Template-Version": sheet.template_version,
        },
    )


@router.post(
    "/students/{student_id}/capture-sheets",
    response_model=CaptureSheetResponse,
    status_code=status.HTTP_202_ACCEPTED,
)
async def attach_capture_sheet_route(
    student_id: UUID,
    payload: CaptureSheetCreateRequest,
    principal: Principal = Depends(get_current_principal),
    db: AsyncSession = Depends(get_db),
    request_id: str = Depends(get_request_id),
) -> CaptureSheetResponse:
    return await attach_capture_sheet(
        db,
        school_id=principal.school_id,
        teacher=principal.teacher,
        student_id=student_id,
        payload=payload,
        request_id=request_id,
    )


@router.get("/students/{student_id}/samples", response_model=list[CharacterSampleResponse])
async def list_character_samples_route(
    student_id: UUID,
    capture_sheet_id: UUID | None = Query(default=None),
    principal: Principal = Depends(get_current_principal),
    db: AsyncSession = Depends(get_db),
) -> list[CharacterSampleResponse]:
    return await list_character_samples(
        db,
        school_id=principal.school_id,
        teacher=principal.teacher,
        student_id=student_id,
        capture_sheet_id=capture_sheet_id,
    )


@router.post(
    "/students/{student_id}/samples",
    response_model=CharacterSampleResponse,
    status_code=status.HTTP_201_CREATED,
)
async def create_character_sample_route(
    student_id: UUID,
    payload: CharacterSampleCreateRequest,
    principal: Principal = Depends(get_current_principal),
    db: AsyncSession = Depends(get_db),
    settings: Settings = Depends(get_settings),
    request_id: str = Depends(get_request_id),
) -> CharacterSampleResponse:
    return await create_character_sample(
        db,
        school_id=principal.school_id,
        teacher=principal.teacher,
        student_id=student_id,
        payload=payload,
        settings=settings,
        request_id=request_id,
    )


@router.patch("/samples/{sample_id}", response_model=CharacterSampleResponse)
async def patch_character_sample_route(
    sample_id: UUID,
    payload: CharacterSamplePatchRequest,
    principal: Principal = Depends(get_current_principal),
    db: AsyncSession = Depends(get_db),
    settings: Settings = Depends(get_settings),
    request_id: str = Depends(get_request_id),
) -> CharacterSampleResponse:
    return await patch_character_sample(
        db,
        school_id=principal.school_id,
        teacher=principal.teacher,
        sample_id=sample_id,
        payload=payload,
        settings=settings,
        request_id=request_id,
    )


@router.get("/students/{student_id}/writing-samples", response_model=list[WritingSampleResponse])
async def list_writing_samples_route(
    student_id: UUID,
    is_verified: bool | None = Query(default=None),
    cursor: str | None = Query(default=None),
    limit: int = Query(default=50, ge=1, le=200),
    principal: Principal = Depends(get_current_principal),
    db: AsyncSession = Depends(get_db),
    storage: StorageBackend = Depends(get_storage),
    settings: Settings = Depends(get_settings),
) -> list[WritingSampleResponse]:
    return await list_writing_samples(
        db,
        storage,
        school_id=principal.school_id,
        teacher=principal.teacher,
        student_id=student_id,
        is_verified=is_verified,
        cursor=cursor,
        limit=limit,
        settings=settings,
    )


@router.post(
    "/students/{student_id}/writing-samples",
    response_model=WritingSampleResponse,
    status_code=status.HTTP_202_ACCEPTED,
)
async def create_writing_sample_route(
    student_id: UUID,
    payload: WritingSampleCreateRequest,
    principal: Principal = Depends(get_current_principal),
    db: AsyncSession = Depends(get_db),
    request_id: str = Depends(get_request_id),
) -> WritingSampleResponse:
    return await create_writing_sample(
        db,
        school_id=principal.school_id,
        teacher=principal.teacher,
        student_id=student_id,
        payload=payload,
        request_id=request_id,
    )


@router.patch("/writing-samples/{writing_sample_id}", response_model=WritingSampleResponse)
async def verify_writing_sample_route(
    writing_sample_id: UUID,
    payload: WritingSampleVerifyRequest,
    principal: Principal = Depends(get_current_principal),
    db: AsyncSession = Depends(get_db),
    settings: Settings = Depends(get_settings),
    request_id: str = Depends(get_request_id),
) -> WritingSampleResponse:
    return await verify_writing_sample(
        db,
        school_id=principal.school_id,
        teacher=principal.teacher,
        writing_sample_id=writing_sample_id,
        payload=payload,
        settings=settings,
        request_id=request_id,
    )


@router.get("/students/{student_id}/profile", response_model=HandwritingProfileResponse)
async def get_student_profile_route(
    student_id: UUID,
    principal: Principal = Depends(get_current_principal),
    db: AsyncSession = Depends(get_db),
    settings: Settings = Depends(get_settings),
) -> HandwritingProfileResponse:
    return await get_student_profile(
        db,
        school_id=principal.school_id,
        teacher=principal.teacher,
        student_id=student_id,
        settings=settings,
    )


@router.post(
    "/research/exports",
    response_model=ResearchExportResponse,
    status_code=status.HTTP_201_CREATED,
)
async def create_research_export_route(
    payload: ResearchExportCreateRequest,
    principal: Principal = Depends(get_current_principal),
    db: AsyncSession = Depends(get_db),
    storage: StorageBackend = Depends(get_storage),
    settings: Settings = Depends(get_settings),
    request_id: str = Depends(get_request_id),
) -> ResearchExportResponse:
    return await create_research_export(
        db,
        storage,
        school_id=principal.school_id,
        teacher=principal.teacher,
        payload=payload,
        settings=settings,
        request_id=request_id,
    )
