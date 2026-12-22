"""Common pagination and helper schemas."""

from __future__ import annotations

import base64
import json
from datetime import datetime
from typing import Generic, TypeVar
from uuid import UUID

from pydantic import BaseModel, Field

from backend.app.core.errors import AppError

T = TypeVar("T")


class CursorPage(BaseModel, Generic[T]):
    items: list[T]
    next_cursor: str | None = None


class HealthResponse(BaseModel):
    status: str = "ok"
    schema_ready: bool
    cloud_ai_enabled: bool
    flags: dict[str, bool] = Field(default_factory=dict)


def encode_cursor(created_at: datetime, item_id: UUID) -> str:
    payload = {"ts": created_at.isoformat(), "id": str(item_id)}
    raw = json.dumps(payload, separators=(",", ":")).encode("utf-8")
    return base64.urlsafe_b64encode(raw).decode("ascii").rstrip("=")


def decode_cursor(cursor: str) -> tuple[datetime, UUID]:
    try:
        padding = "=" * (-len(cursor) % 4)
        raw = base64.urlsafe_b64decode((cursor + padding).encode("ascii")).decode("utf-8")
        data = json.loads(raw)
        return datetime.fromisoformat(data["ts"]), UUID(data["id"])
    except Exception as exc:
        raise AppError(400, "INVALID_CURSOR", "Malformed pagination cursor.") from exc
