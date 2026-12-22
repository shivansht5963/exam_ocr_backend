"""Privacy-safe audit log writer that strips URLs, credentials, and raw answers."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any
from uuid import UUID

from sqlalchemy.ext.asyncio import AsyncSession

from backend.app.db.models import AuditLog

SCRUBBED_AUDIT_KEYS: frozenset[str] = frozenset(
    {
        "url",
        "signed_url",
        "upload_url",
        "access_url",
        "download_urls",
        "upload_urls",
        "token",
        "access_token",
        "refresh_token",
        "worker_token",
        "lease_token",
        "password",
        "password_hash",
        "secret",
        "api_key",
        "groq_api_key",
        "authorization",
        "transcript_text",
        "raw_text",
        "true_transcript",
        "image",
        "image_bytes",
    }
)


def scrub_metadata(value: Any) -> Any:
    """Recursively remove sensitive keys, URLs, credentials, and raw image/text bytes."""
    if value is None:
        return None
    if isinstance(value, (bytes, bytearray, memoryview)):
        return "[REDACTED_BYTES]"
    if isinstance(value, Mapping):
        cleaned: dict[str, Any] = {}
        for k, v in value.items():
            key_str = str(k)
            key_lower = key_str.strip().lower()
            if key_lower in SCRUBBED_AUDIT_KEYS or "signed_url" in key_lower:
                continue
            cleaned[key_str] = scrub_metadata(v)
        return cleaned
    if isinstance(value, (list, tuple)):
        return [scrub_metadata(item) for item in value]
    if isinstance(value, UUID):
        return str(value)
    return value


async def write_audit_log(
    session: AsyncSession,
    *,
    school_id: UUID,
    actor_type: str,
    actor_id: UUID | None,
    action: str,
    resource_type: str,
    resource_id: UUID | None = None,
    revision: int | None = None,
    reason: str | None = None,
    request_id: str = "",
    metadata: dict[str, Any] | None = None,
) -> AuditLog:
    """Stage a scrubbed AuditLog record in the active transaction."""
    scrubbed = scrub_metadata(metadata) if metadata is not None else None
    entry = AuditLog(
        school_id=school_id,
        actor_type=actor_type,
        actor_id=actor_id,
        action=action,
        resource_type=resource_type,
        resource_id=resource_id,
        revision=revision,
        reason=reason,
        request_id=request_id or "internal",
        metadata_json=scrubbed,
    )
    session.add(entry)
    return entry
