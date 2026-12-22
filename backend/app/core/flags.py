"""Feature-flag FastAPI dependency."""

from __future__ import annotations

from collections.abc import Callable

from fastapi import Depends

from backend.app.config import Settings, get_settings
from backend.app.core.errors import AppError


def require_feature(flag_name: str) -> Callable[[Settings], None]:
    """Return a FastAPI dependency that enforces a boolean setting flag."""

    def _check_feature(settings: Settings = Depends(get_settings)) -> None:
        if not bool(getattr(settings, flag_name, False)):
            raise AppError(
                status_code=404,
                error_code="FEATURE_DISABLED",
                message=f"Feature '{flag_name}' is disabled.",
            )

    return _check_feature
