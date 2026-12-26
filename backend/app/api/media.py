"""Media presign, confirm, status, access, delete, and local HMAC storage endpoints."""

from __future__ import annotations

import mimetypes
from asyncio import to_thread
from uuid import UUID

from fastapi import APIRouter, Body, Depends, Request, Response, status
from fastapi.responses import JSONResponse, StreamingResponse
from sqlalchemy import select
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
from backend.app.core.errors import AppError
from backend.app.core.security import verify_storage_token
from backend.app.db.models import AIJob, MediaObject
from backend.app.schemas.media import (
    ConfirmUploadRequest,
    MediaAccessResponse,
    MediaDeleteResponse,
    MediaStatusResponse,
    PresignUploadRequest,
    PresignUploadResponse,
)
from backend.app.services.auth_service import verify_class_access
from backend.app.services.idempotency_service import (
    check_idempotency,
    compute_request_sha256,
    save_idempotency,
)
from backend.app.services.storage_service import (
    LocalObjectStorageBackend,
    STREAM_CHUNK_BYTES,
    StorageBackend,
    confirm_upload,
    delete_media_object,
    get_media_access_url,
    presign_upload,
)
from shared.schemas import MediaLifecycleState, UserRole

router = APIRouter(tags=["media"])


def _to_media_status(
    media: MediaObject,
    *,
    job_id: UUID | None = None,
    warnings: list[str] | None = None,
) -> MediaStatusResponse:
    return MediaStatusResponse(
        media_id=media.id,
        school_id=media.school_id,
        owner_teacher_id=media.owner_teacher_id,
        purpose=media.purpose,
        mime_type=media.mime_type,
        claimed_size_bytes=media.claimed_size_bytes,
        verified_size_bytes=media.verified_size_bytes,
        verified_sha256=media.verified_sha256,
        width_px=media.width_px,
        height_px=media.height_px,
        page_count=media.page_count,
        lifecycle_state=media.lifecycle_state,
        rejection_code=media.rejection_code,
        final_key=media.final_key,
        canonical_media_id=media.canonical_media_id,
        job_id=job_id,
        warnings=warnings or [],
        retention_until=media.retention_until,
        created_at=media.created_at,
        verified_at=media.verified_at,
        purged_at=media.purged_at,
    )


@router.post("/uploads/presign", status_code=status.HTTP_201_CREATED)
async def presign_media_upload(
    payload: PresignUploadRequest,
    principal: Principal = Depends(get_current_principal),
    db: AsyncSession = Depends(get_db),
    storage: StorageBackend = Depends(get_storage),
    settings: Settings = Depends(get_settings),
    idempotency_key: str | None = Depends(get_idempotency_key),
    request_id: str = Depends(get_request_id),
) -> JSONResponse:
    route = "POST /v1/uploads/presign"
    req_hash = compute_request_sha256(payload.model_dump(mode="json"))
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

    if payload.class_id is not None:
        await verify_class_access(
            db,
            school_id=principal.school_id,
            teacher=principal.teacher,
            class_id=payload.class_id,
            allow_admin=False,
        )

    media, upload_url, expires_at = await presign_upload(
        db,
        storage,
        school_id=principal.school_id,
        teacher=principal.teacher,
        purpose=payload.purpose,
        mime_type=payload.mime_type,
        size_bytes=payload.size_bytes,
        settings=settings,
        request_id=request_id,
    )
    body = PresignUploadResponse(
        media_id=media.id,
        upload_url=upload_url,
        expires_at=expires_at,
        headers={"Content-Type": media.mime_type},
        lifecycle_state=media.lifecycle_state,
    ).model_dump(mode="json")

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
    return JSONResponse(status_code=status_code, content=saved_body)


@router.post("/uploads/{media_id}/confirm")
async def confirm_media_upload(
    media_id: UUID,
    payload: ConfirmUploadRequest | None = Body(default=None),
    principal: Principal = Depends(get_current_principal),
    db: AsyncSession = Depends(get_db),
    storage: StorageBackend = Depends(get_storage),
    settings: Settings = Depends(get_settings),
    idempotency_key: str | None = Depends(get_idempotency_key),
    request_id: str = Depends(get_request_id),
) -> JSONResponse:
    route = f"POST /v1/uploads/{media_id}/confirm"
    req_hash = compute_request_sha256(
        {
            "media_id": str(media_id),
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

    http_status, media, job_id, warnings = await confirm_upload(
        db,
        storage,
        school_id=principal.school_id,
        teacher=principal.teacher,
        media_id=media_id,
        request_id=request_id,
        local_bank_pdf=settings.LOCAL_BANK_PDF and settings.ENABLE_QUESTION_BANKS,
    )
    body = _to_media_status(media, job_id=job_id, warnings=warnings).model_dump(mode="json")
    status_code, saved_body = await save_idempotency(
        db,
        school_id=principal.school_id,
        caller_id=principal.teacher_id,
        route=route,
        idempotency_key=idempotency_key,
        request_sha256=req_hash,
        status_code=http_status,
        response_json=body,
    )
    await db.commit()
    return JSONResponse(status_code=status_code, content=saved_body)


@router.get("/uploads/{media_id}", response_model=MediaStatusResponse)
async def get_upload_status(
    media_id: UUID,
    principal: Principal = Depends(get_current_principal),
    db: AsyncSession = Depends(get_db),
) -> MediaStatusResponse:
    media = await db.scalar(
        select(MediaObject).where(
            MediaObject.school_id == principal.school_id,
            MediaObject.id == media_id,
        )
    )
    if media is None:
        raise AppError(404, "MEDIA_NOT_FOUND", "Media object not found.")
    if media.owner_teacher_id != principal.teacher_id and principal.role != UserRole.SCHOOL_ADMIN:
        raise AppError(403, "MEDIA_ACCESS_DENIED", "You do not have access to this media.")

    job_id: UUID | None = None
    if media.lifecycle_state == MediaLifecycleState.VERIFYING:
        job_id = await db.scalar(
            select(AIJob.id).where(
                AIJob.school_id == principal.school_id,
                AIJob.idempotency_key == f"verify_media:{media.id}",
            )
        )
    warnings = ["DUPLICATE_UPLOAD_DETECTED"] if media.canonical_media_id else []
    return _to_media_status(media, job_id=job_id, warnings=warnings)


@router.get("/media/{media_id}/access", response_model=MediaAccessResponse)
async def get_media_access(
    media_id: UUID,
    principal: Principal = Depends(get_current_principal),
    db: AsyncSession = Depends(get_db),
    storage: StorageBackend = Depends(get_storage),
    settings: Settings = Depends(get_settings),
) -> MediaAccessResponse:
    media, access_url, expires_at = await get_media_access_url(
        db,
        storage,
        school_id=principal.school_id,
        teacher=principal.teacher,
        media_id=media_id,
        settings=settings,
    )
    return MediaAccessResponse(
        media_id=media.id,
        access_url=access_url,
        expires_at=expires_at,
    )


@router.delete("/media/{media_id}", response_model=MediaDeleteResponse)
async def delete_media(
    media_id: UUID,
    principal: Principal = Depends(get_current_principal),
    db: AsyncSession = Depends(get_db),
    storage: StorageBackend = Depends(get_storage),
    request_id: str = Depends(get_request_id),
) -> MediaDeleteResponse:
    media = await delete_media_object(
        db,
        storage,
        school_id=principal.school_id,
        teacher=principal.teacher,
        media_id=media_id,
        request_id=request_id,
    )
    return MediaDeleteResponse(
        media_id=media.id,
        lifecycle_state=media.lifecycle_state,
        deleted=True,
    )


@router.put("/storage/local/{token}")
async def local_storage_put(
    token: str,
    request: Request,
    storage: StorageBackend = Depends(get_storage),
    settings: Settings = Depends(get_settings),
) -> Response:
    """Signed local upload endpoint (exempt from teacher Bearer auth)."""
    if not isinstance(storage, LocalObjectStorageBackend):
        raise AppError(404, "NOT_FOUND", "Local storage endpoint is disabled.")

    payload = verify_storage_token(token, settings.STORAGE_SIGNING_SECRET)
    if payload.get("op") != "PUT":
        raise AppError(403, "INVALID_STORAGE_OP", "Token is not valid for PUT.")

    key = str(payload["key"])
    storage.resolve_safe(key)

    expected_ct = str(payload.get("content_type") or "").strip().lower()
    header_ct = (request.headers.get("content-type") or "").split(";", 1)[0].strip().lower()
    if expected_ct and header_ct and header_ct != expected_ct:
        raise AppError(
            415,
            "CONTENT_TYPE_MISMATCH",
            f"Expected Content-Type {expected_ct!r}, got {header_ct!r}.",
        )

    max_bytes = int(payload.get("max_bytes") or 0)
    total = 0
    buf = bytearray()
    async for chunk in request.stream():
        total += len(chunk)
        if max_bytes > 0 and total > max_bytes:
            raise AppError(413, "PAYLOAD_TOO_LARGE", "Upload exceeds signed max_bytes.")
        buf.extend(chunk)

    await to_thread(storage.put_bytes, key, bytes(buf), expected_ct)
    return Response(status_code=status.HTTP_200_OK)


@router.get("/storage/local/{token}")
async def local_storage_get(
    token: str,
    storage: StorageBackend = Depends(get_storage),
    settings: Settings = Depends(get_settings),
) -> Response:
    """Signed local download endpoint (exempt from teacher Bearer auth)."""
    if not isinstance(storage, LocalObjectStorageBackend):
        raise AppError(404, "NOT_FOUND", "Local storage endpoint is disabled.")

    payload = verify_storage_token(token, settings.STORAGE_SIGNING_SECRET)
    if payload.get("op") != "GET":
        raise AppError(403, "INVALID_STORAGE_OP", "Token is not valid for GET.")

    key = str(payload["key"])
    target = storage.resolve_safe(key)
    if not await to_thread(storage.exists, key):
        raise AppError(404, "STORAGE_OBJECT_NOT_FOUND", "Stored object not found.")

    guessed_type, _ = mimetypes.guess_type(target.name)
    media_type = guessed_type or "application/octet-stream"
    if storage.bucket_name == "kaggle":
        data = await to_thread(storage.get_bytes, key)
        return Response(content=data, media_type=media_type, headers={"Cache-Control": "private, no-store"})
    return StreamingResponse(
        storage.iter_chunks(key, chunk_size=STREAM_CHUNK_BYTES),
        media_type=media_type,
    )
