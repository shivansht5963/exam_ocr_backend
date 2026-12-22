"""Optimistic concurrency ETag / If-Match parser and validator."""

from __future__ import annotations

import re

from backend.app.core.errors import AppError

_ETAG_RE = re.compile(r'^(?:[Ww]/)?"?(\d+)"?$')


def parse_if_match(
    header_val: str | None,
    body_etag: int | str | None = None,
) -> int | None:
    """Normalize `W/\"1\"`, `\"1\"`, or `1` into an integer ETag.

    `If-Match` header takes precedence over `body_etag`.
    Returns `None` if neither is provided. Raises `412` on malformed ETag values.
    """
    raw: str | int | None = header_val if header_val is not None else body_etag
    if raw is None:
        return None
    if isinstance(raw, bool):
        raise AppError(412, "PRECONDITION_FAILED", "Invalid ETag value.")
    if isinstance(raw, int):
        if raw < 1:
            raise AppError(412, "PRECONDITION_FAILED", "Invalid ETag value.")
        return raw
    text = str(raw).strip()
    if not text:
        raise AppError(412, "PRECONDITION_FAILED", "Empty If-Match header.")
    match = _ETAG_RE.match(text)
    if not match:
        raise AppError(
            412,
            "PRECONDITION_FAILED",
            f"Malformed ETag / If-Match value: {text!r}",
        )
    parsed = int(match.group(1))
    if parsed < 1:
        raise AppError(412, "PRECONDITION_FAILED", "ETag version must be >= 1.")
    return parsed


def verify_etag(
    current_etag: int,
    header_val: str | None,
    body_etag: int | str | None = None,
) -> None:
    """Check expected ETag (if supplied) against current_etag, raising 412 on mismatch."""
    expected = parse_if_match(header_val, body_etag)
    if expected is not None and expected != current_etag:
        raise AppError(
            412,
            "PRECONDITION_FAILED",
            f"ETag mismatch: expected {expected}, current is {current_etag}.",
            details={"expected_etag": expected, "current_etag": current_etag},
        )


def format_etag(etag: int) -> str:
    """Format integer etag as strong HTTP ETag header value."""
    return f'"{etag}"'
