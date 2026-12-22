"""Health check endpoint."""

from __future__ import annotations

from fastapi import APIRouter, Depends, Request

from backend.app.config import Settings, get_settings
from backend.app.schemas.common import HealthResponse

router = APIRouter(tags=["health"])


@router.get("/health", response_model=HealthResponse)
async def health_check(
    request: Request,
    settings: Settings = Depends(get_settings),
) -> HealthResponse:
    schema_ready = bool(getattr(request.app.state, "schema_ready", False))
    return HealthResponse(
        status="ok",
        schema_ready=schema_ready,
        cloud_ai_enabled=bool(settings.CLOUD_AI_ENABLED),
        flags={
            "question_banks": bool(settings.ENABLE_QUESTION_BANKS),
            "handwriting_profiles": bool(settings.ENABLE_HANDWRITING_PROFILES),
        },
    )
