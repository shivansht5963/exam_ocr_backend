"""Privacy-safe logging configuration and redaction filter."""

from __future__ import annotations

import logging
import re
from collections.abc import Mapping
from typing import Any

SENSITIVE_KEYS: frozenset[str] = frozenset(
    {
        "authorization",
        "password",
        "password_hash",
        "secret",
        "token",
        "access_token",
        "refresh_token",
        "worker_token",
        "lease_token",
        "jwt",
        "api_key",
        "groq_api_key",
        "hf_token",
        "modal_proxy_key",
        "modal_proxy_secret",
        "url",
        "signed_url",
        "upload_url",
        "access_url",
        "download_urls",
        "upload_urls",
        "transcript_text",
        "raw_text",
        "true_transcript",
        "reference_text",
        "image",
        "image_bytes",
    }
)

_BEARER_RE = re.compile(r"(Bearer\s+)[A-Za-z0-9\-._~+/]+=*", re.IGNORECASE)
_JWT_RE = re.compile(r"\beyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\b")
_LOCAL_STORAGE_TOKEN_RE = re.compile(r"(/v1/storage/local/)[^\s\"'&?]+")
_PRESIGN_QUERY_RE = re.compile(
    r"(https?://[^\s\"']+\?(?:[^\s\"']*?(?:X-Amz-Signature|Signature|token|sig)=)[^\s\"']+)",
    re.IGNORECASE,
)
_KV_SECRET_RE = re.compile(
    r"(?i)\b(password|secret|token|hf_token|groq_api_key|modal_proxy_key|modal_proxy_secret|authorization|transcript_text|raw_text|signed_url|upload_url|access_url)\s*([=:])\s*([^\s,;\"']+|\"[^\"]*\"|'[^']*')"
)


def redact_text(value: str) -> str:
    """Scrub secrets, JWTs, signed URLs, and raw transcript/password kv pairs from text."""
    s = _BEARER_RE.sub(r"\1[REDACTED]", value)
    s = re.sub(r"\b(?:hf_|gsk_|folio_run_)[A-Za-z0-9_-]{8,}", "[REDACTED]", s)
    s = _JWT_RE.sub("[REDACTED_JWT]", s)
    s = _LOCAL_STORAGE_TOKEN_RE.sub(r"\1[REDACTED_TOKEN]", s)
    s = _PRESIGN_QUERY_RE.sub("[REDACTED_SIGNED_URL]", s)
    s = _KV_SECRET_RE.sub(r"\1\2[REDACTED]", s)
    return s


def redact_value(value: Any) -> Any:
    """Recursively redact sensitive keys/values in structured log arguments."""
    if isinstance(value, str):
        return redact_text(value)
    if isinstance(value, bytes):
        return f"<bytes:{len(value)}>"
    if isinstance(value, Mapping):
        cleaned: dict[Any, Any] = {}
        for k, v in value.items():
            if str(k).strip().lower() in SENSITIVE_KEYS:
                cleaned[k] = "[REDACTED]"
            else:
                cleaned[k] = redact_value(v)
        return cleaned
    if isinstance(value, tuple):
        return tuple(redact_value(v) for v in value)
    if isinstance(value, list):
        return [redact_value(v) for v in value]
    if type(value).__name__ == "URL" or hasattr(value, "raw_path"):
        return redact_text(str(value))
    return value


class RedactingFilter(logging.Filter):
    """Logging filter that scrubs credentials, signed URLs, and raw answers."""

    def filter(self, record: logging.LogRecord) -> bool:
        if isinstance(record.msg, str):
            record.msg = redact_text(record.msg)
        if record.args:
            if isinstance(record.args, Mapping):
                record.args = redact_value(record.args)
            elif isinstance(record.args, tuple):
                record.args = tuple(redact_value(a) for a in record.args)
            else:
                record.args = redact_value(record.args)
        for key in list(record.__dict__.keys()):
            if key.lower() in SENSITIVE_KEYS:
                setattr(record, key, "[REDACTED]")
        return True


def configure_logging(level: str = "INFO") -> None:
    """Install root logging configuration with RedactingFilter attached."""
    for noisy in ("httpx", "httpx2", "gradio_client"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    root = logging.getLogger()
    numeric_level = getattr(logging, level.upper(), logging.INFO)
    root.setLevel(numeric_level)
    if not root.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(
            logging.Formatter("%(asctime)s %(levelname)s [%(name)s] %(message)s")
        )
        root.addHandler(handler)
    redactor = RedactingFilter()
    for handler in root.handlers:
        if not any(isinstance(f, RedactingFilter) for f in handler.filters):
            handler.addFilter(redactor)
    for logger_name in ("uvicorn", "uvicorn.access", "uvicorn.error", "httpx"):
        lg = logging.getLogger(logger_name)
        if not any(isinstance(f, RedactingFilter) for f in lg.filters):
            lg.addFilter(redactor)
