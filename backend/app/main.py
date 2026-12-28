"""FastAPI application entrypoint with lifespan migrations, request IDs, and error envelopes."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from uuid import uuid4

from fastapi import FastAPI, Request, Response

from backend.app.api.router import build_api_router
from backend.app.config import Settings, get_settings
from backend.app.core.errors import register_exception_handlers
from backend.app.core.logging import configure_logging
from backend.app.db.seed import run_startup_migrations_and_seed
from backend.app.db.session import create_db_engine, create_session_maker


def create_app(settings_override: Settings | None = None) -> FastAPI:
    """Create and configure the FastAPI application."""
    settings = settings_override or get_settings()
    configure_logging(settings.LOG_LEVEL)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        cfg = settings_override or get_settings()
        cfg.check_production()
        engine = create_db_engine(cfg.DATABASE_URL)
        session_maker = create_session_maker(engine)
        app.state.settings = cfg
        app.state.db_engine = engine
        app.state.session_maker = session_maker
        app.state.schema_ready = False

        await run_startup_migrations_and_seed(engine, cfg)
        app.state.schema_ready = True
        background = []
        if cfg.kaggle_token_configured and cfg.ENVIRONMENT.lower() in {"production", "prod"}:
            from backend.app.services.kaggle_launch import check_connection

            background.append(asyncio.create_task(check_connection(session_maker, cfg)))
        if cfg.kaggle_launch_configured and cfg.KAGGLE_SESSION_ORIGIN:
            from backend.app.services.worker_session import monitor

            background.append(asyncio.create_task(monitor(session_maker, cfg)))
        # Local development can also authenticate via the Kaggle CLI's OAuth cache.
        if cfg.STORAGE_BACKEND == "kaggle" and (
            cfg.kaggle_token_configured or cfg.ENVIRONMENT.lower() not in {"prod", "production"}
        ):
            from backend.app.services.kaggle_storage import archive_loop
            background.append(asyncio.create_task(archive_loop(cfg)))
        try:
            yield
        finally:
            for task in background:
                task.cancel()
            await asyncio.gather(*background, return_exceptions=True)
            await engine.dispose()

    app = FastAPI(
        title=settings.APP_NAME,
        version=settings.APP_VERSION,
        lifespan=lifespan,
    )

    if settings_override is not None:
        app.dependency_overrides[get_settings] = lambda: settings_override

    from fastapi.middleware.cors import CORSMiddleware

    env_name = (getattr(settings, "ENVIRONMENT", "development") or "development").strip().lower()
    dev_origin_regex = (
        r"^https?://(localhost|127\.0\.0\.1|10\.\d+\.\d+\.\d+|192\.168\.\d+\.\d+|172\.(?:1[6-9]|2\d|3[0-1])\.\d+\.\d+)(:\d+)?$"
        if settings.CORS_ALLOW_ORIGINS is None and env_name in {"development", "dev", "local"}
        else None
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_allow_origins_list,
        allow_origin_regex=dev_origin_regex,
        allow_credentials=False,
        allow_methods=["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"],
        allow_headers=["*"],
        expose_headers=[
            "ETag",
            "X-Request-Id",
            "X-Sheet-Code",
            "X-Capture-Sheet-Id",
            "X-Template-Version",
            "Retry-After",
        ],
    )

    @app.middleware("http")
    async def request_id_middleware(request: Request, call_next) -> Response:
        req_id = request.headers.get("X-Request-Id") or str(uuid4())
        request.state.request_id = req_id
        response = await call_next(request)
        response.headers.setdefault("X-Request-Id", req_id)
        return response

    register_exception_handlers(app)
    app.include_router(build_api_router())
    return app


app = create_app()
