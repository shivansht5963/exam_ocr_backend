"""Argon2id password hashing, HS256 JWT tokens, refresh tokens, and HMAC storage tokens."""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import secrets
from datetime import datetime, timedelta, timezone
from typing import Any
from uuid import UUID, uuid4

import jwt
from argon2 import PasswordHasher
from argon2.exceptions import InvalidHashError, VerifyMismatchError

from backend.app.core.errors import AppError

_ARGON2_HASHER = PasswordHasher(memory_cost=19456, time_cost=2, parallelism=1)


def hash_password(plain_password: str) -> str:
    """Hash a password using Argon2id (m=19456, t=2, p=1)."""
    return _ARGON2_HASHER.hash(plain_password)


def verify_password(plain_password: str, password_hash: str) -> bool:
    """Verify a password against an Argon2id hash."""
    try:
        return _ARGON2_HASHER.verify(password_hash, plain_password)
    except (VerifyMismatchError, InvalidHashError):
        return False


def generate_opaque_token(num_bytes: int = 32) -> str:
    """Generate a cryptographically random 256-bit (default) URL-safe opaque token."""
    return secrets.token_urlsafe(num_bytes)


def hash_token(token: str) -> str:
    """Return hex SHA-256 hash of an opaque token or worker bearer secret."""
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


def create_access_token(
    *,
    teacher_id: UUID,
    school_id: UUID,
    role: str,
    session_id: UUID,
    secret: str,
    algorithm: str = "HS256",
    expires_minutes: int = 15,
    now: datetime | None = None,
) -> tuple[str, int]:
    """Create a short-lived HS256 JWT access token returning (token, expires_in_seconds)."""
    issued_at = now or datetime.now(timezone.utc)
    expires_in = expires_minutes * 60
    exp_at = issued_at + timedelta(seconds=expires_in)
    payload = {
        "sub": str(teacher_id),
        "school_id": str(school_id),
        "role": role,
        "sid": str(session_id),
        "iat": int(issued_at.timestamp()),
        "exp": int(exp_at.timestamp()),
        "jti": str(uuid4()),
    }
    token = jwt.encode(payload, secret, algorithm=algorithm)
    return token, expires_in


def decode_access_token(
    token: str,
    *,
    secret: str,
    algorithm: str = "HS256",
) -> dict[str, Any]:
    """Decode and validate an HS256 JWT access token."""
    try:
        payload = jwt.decode(
            token,
            secret,
            algorithms=[algorithm],
            options={"require": ["sub", "school_id", "role", "sid", "iat", "exp", "jti"]},
        )
        return payload
    except jwt.ExpiredSignatureError as exc:
        raise AppError(401, "TOKEN_EXPIRED", "Access token has expired.") from exc
    except jwt.PyJWTError as exc:
        raise AppError(401, "INVALID_TOKEN", "Invalid access token.") from exc


def _b64url_encode(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode("ascii")


def _b64url_decode(data: str) -> bytes:
    padding = "=" * (-len(data) % 4)
    return base64.urlsafe_b64decode((data + padding).encode("ascii"))


def sign_storage_token(payload: dict[str, Any], secret: str) -> str:
    """Create an HMAC-SHA256 signed local storage token."""
    raw_json = json.dumps(payload, separators=(",", ":"), sort_keys=True).encode("utf-8")
    body = _b64url_encode(raw_json)
    sig = hmac.new(secret.encode("utf-8"), body.encode("ascii"), hashlib.sha256).digest()
    return f"{body}.{_b64url_encode(sig)}"


def verify_storage_token(
    token: str,
    secret: str,
    *,
    now: datetime | None = None,
) -> dict[str, Any]:
    """Verify HMAC-SHA256 signature and expiration on a local storage token."""
    if "." not in token:
        raise AppError(403, "INVALID_STORAGE_TOKEN", "Malformed storage token.")
    body, sig_b64 = token.split(".", 1)
    expected_sig = hmac.new(
        secret.encode("utf-8"), body.encode("ascii"), hashlib.sha256
    ).digest()
    try:
        provided_sig = _b64url_decode(sig_b64)
    except Exception as exc:
        raise AppError(403, "INVALID_STORAGE_TOKEN", "Malformed storage token signature.") from exc

    if not hmac.compare_digest(expected_sig, provided_sig):
        raise AppError(403, "INVALID_STORAGE_TOKEN", "Invalid storage token signature.")

    try:
        payload = json.loads(_b64url_decode(body).decode("utf-8"))
    except Exception as exc:
        raise AppError(403, "INVALID_STORAGE_TOKEN", "Corrupt storage token payload.") from exc

    if not isinstance(payload, dict) or "exp" not in payload or "key" not in payload:
        raise AppError(403, "INVALID_STORAGE_TOKEN", "Incomplete storage token payload.")

    current_ts = int((now or datetime.now(timezone.utc)).timestamp())
    if int(payload["exp"]) < current_ts:
        raise AppError(403, "STORAGE_TOKEN_EXPIRED", "Signed storage URL has expired.")
    return payload
