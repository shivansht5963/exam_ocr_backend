"""Health check endpoint."""

from __future__ import annotations

import asyncio

from fastapi import APIRouter, Depends, Request, Response
from sqlalchemy import text

from backend.app.core.errors import AppError

from backend.app.config import Settings, get_settings
from backend.app.schemas.common import HealthResponse

router = APIRouter(tags=["health"])


@router.get("/health", response_model=HealthResponse)
async def health_check(
    request: Request,
    response: Response,
    settings: Settings = Depends(get_settings),
) -> HealthResponse:
    schema_ready = bool(getattr(request.app.state, "schema_ready", False))

    async def ping_database():
        async with request.app.state.db_engine.connect() as connection:
            await connection.execute(text("SELECT 1"))

    try:
        await asyncio.wait_for(ping_database(), timeout=3)
    except Exception:
        raise AppError(503, "DATABASE_UNAVAILABLE", "Database unavailable.", retryable=True,
                       headers={"Cache-Control": "no-store"}) from None
    response.headers["Cache-Control"] = "no-store"
    return HealthResponse(
        status="ok",
        schema_ready=schema_ready,
        cloud_ai_enabled=settings.cloud_configured,
        flags={
            "hf_ocr_configured": settings.OCR_PROVIDER == "huggingface" and bool(settings.HF_TOKEN),
            "kaggle_launch_configured": settings.kaggle_launch_configured,
            "kaggle_archive_configured": settings.kaggle_archive_configured,
            "question_banks": bool(settings.ENABLE_QUESTION_BANKS),
            "handwriting_profiles": bool(settings.ENABLE_HANDWRITING_PROFILES),
        },
    )
