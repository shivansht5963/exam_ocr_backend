"""Request idempotency key lookup, replay, and conflict detection."""

from __future__ import annotations

import hashlib
import json
from typing import Any
from uuid import UUID

from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from backend.app.core.errors import AppError
from backend.app.db.models import RequestKey


def compute_request_sha256(payload: Any) -> str:
    """Compute canonical SHA-256 digest of a request payload."""
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


async def check_idempotency(
    session: AsyncSession,
    *,
    school_id: UUID,
    caller_id: UUID,
    route: str,
    idempotency_key: str | None,
    request_sha256: str,
) -> tuple[int, dict[str, Any]] | None:
    """Return cached (status_code, response_json) or raise 409 on payload mismatch."""
    if not idempotency_key:
        return None

    stmt = select(RequestKey).where(
        RequestKey.school_id == school_id,
        RequestKey.caller_id == caller_id,
        RequestKey.route == route,
        RequestKey.idempotency_key == idempotency_key,
    )
    existing = await session.scalar(stmt)
    if existing is None:
        return None

    if existing.request_sha256 != request_sha256:
        raise AppError(
            409,
            "IDEMPOTENCY_CONFLICT",
            "Idempotency-Key was already used with a different request payload.",
        )
    return existing.status_code, existing.response_json


async def save_idempotency(
    session: AsyncSession,
    *,
    school_id: UUID,
    caller_id: UUID,
    route: str,
    idempotency_key: str | None,
    request_sha256: str,
    status_code: int,
    response_json: dict[str, Any],
) -> tuple[int, dict[str, Any]]:
    """Persist an idempotency key inside a savepoint, handling concurrent IntegrityError."""
    if not idempotency_key:
        return status_code, response_json

    record = RequestKey(
        school_id=school_id,
        caller_id=caller_id,
        route=route,
        idempotency_key=idempotency_key,
        request_sha256=request_sha256,
        status_code=status_code,
        response_json=response_json,
    )
    try:
        async with session.begin_nested():
            session.add(record)
            await session.flush()
        return status_code, response_json
    except IntegrityError:
        stmt = select(RequestKey).where(
            RequestKey.school_id == school_id,
            RequestKey.caller_id == caller_id,
            RequestKey.route == route,
            RequestKey.idempotency_key == idempotency_key,
        )
        existing = await session.scalar(stmt)
        if existing is not None:
            if existing.request_sha256 != request_sha256:
                raise AppError(
                    409,
                    "IDEMPOTENCY_CONFLICT",
                    "Idempotency-Key was already used with a different request payload.",
                )
            return existing.status_code, existing.response_json
        raise
