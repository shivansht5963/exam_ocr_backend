"""Application error types and FastAPI exception handlers returning ErrorEnvelope."""

from __future__ import annotations

import logging
from typing import Any
from uuid import uuid4

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from shared.schemas import ErrorEnvelope

logger = logging.getLogger(__name__)


class AppError(Exception):
    """Structured domain/HTTP error serialized as ErrorEnvelope."""

    def __init__(
        self,
        status_code: int,
        error_code: str,
        message: str,
        *,
        retryable: bool = False,
        retry_after_seconds: int | None = None,
        details: dict[str, Any] | None = None,
        headers: dict[str, str] | None = None,
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.error_code = error_code
        self.message = message
        self.retryable = retryable
        self.retry_after_seconds = retry_after_seconds
        self.details = details
        self.headers = headers or {}


def _get_request_id(request: Request) -> str:
    req_id = getattr(request.state, "request_id", None)
    if req_id:
        return str(req_id)
    header_id = request.headers.get("X-Request-Id")
    if header_id:
        return header_id
    return str(uuid4())


def _envelope_response(
    status_code: int,
    envelope: ErrorEnvelope,
    headers: dict[str, str] | None = None,
) -> JSONResponse:
    resp_headers = dict(headers or {})
    resp_headers["X-Request-Id"] = envelope.request_id
    if envelope.retry_after_seconds is not None:
        resp_headers.setdefault("Retry-After", str(envelope.retry_after_seconds))
    return JSONResponse(
        status_code=status_code,
        content=envelope.model_dump(mode="json"),
        headers=resp_headers,
    )


def register_exception_handlers(app: FastAPI) -> None:
    """Attach ErrorEnvelope handlers for AppError, HTTPException, validation, and 500s."""

    @app.exception_handler(AppError)
    async def handle_app_error(request: Request, exc: AppError) -> JSONResponse:
        request_id = _get_request_id(request)
        envelope = ErrorEnvelope(
            error_code=exc.error_code,
            message=exc.message,
            request_id=request_id,
            retryable=exc.retryable,
            retry_after_seconds=exc.retry_after_seconds,
            details=exc.details,
        )
        return _envelope_response(exc.status_code, envelope, exc.headers)

    @app.exception_handler(HTTPException)
    async def handle_http_exception(request: Request, exc: HTTPException) -> JSONResponse:
        request_id = _get_request_id(request)
        code_map = {
            400: "BAD_REQUEST",
            401: "UNAUTHORIZED",
            403: "FORBIDDEN",
            404: "NOT_FOUND",
            409: "CONFLICT",
            412: "PRECONDITION_FAILED",
            413: "PAYLOAD_TOO_LARGE",
            422: "UNPROCESSABLE_ENTITY",
            429: "RATE_LIMITED",
        }
        error_code = code_map.get(exc.status_code, f"HTTP_{exc.status_code}")
        message = str(exc.detail) if exc.detail else "Request failed"
        envelope = ErrorEnvelope(
            error_code=error_code,
            message=message,
            request_id=request_id,
            retryable=exc.status_code in {429, 502, 503, 504},
        )
        return _envelope_response(exc.status_code, envelope, dict(exc.headers or {}))

    @app.exception_handler(RequestValidationError)
    async def handle_validation_error(
        request: Request, exc: RequestValidationError
    ) -> JSONResponse:
        request_id = _get_request_id(request)
        safe_errors = []
        for err in exc.errors():
            safe_errors.append(
                {
                    "loc": list(err.get("loc", ())),
                    "msg": str(err.get("msg", "Invalid value")),
                    "type": str(err.get("type", "value_error")),
                }
            )
        envelope = ErrorEnvelope(
            error_code="VALIDATION_ERROR",
            message="Request validation failed",
            request_id=request_id,
            retryable=False,
            details={"errors": safe_errors},
        )
        return _envelope_response(422, envelope)

    @app.exception_handler(Exception)
    async def handle_unexpected_error(request: Request, exc: Exception) -> JSONResponse:
        request_id = _get_request_id(request)
        logger.exception("Unhandled error for request_id=%s", request_id, exc_info=exc)
        envelope = ErrorEnvelope(
            error_code="INTERNAL_SERVER_ERROR",
            message="An unexpected internal error occurred.",
            request_id=request_id,
            retryable=False,
        )
        return _envelope_response(500, envelope)
