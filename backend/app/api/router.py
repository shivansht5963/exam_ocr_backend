"""Versioned /v1 API router with dynamic discovery for downstream milestone routers."""

from __future__ import annotations

import importlib

from fastapi import APIRouter

from backend.app.api import admin, auth, health, media, roster

OPTIONAL_ROUTER_MODULES: tuple[str, ...] = (
    "jobs",
    "worker",
    "exams",
    "submissions",
    "marking",
    "qbank",
    "profiles",
)

OPTIONAL_SERVICE_MODULES: tuple[str, ...] = (
    "storage_service",
    "job_service",
    "exam_service",
    "submission_service",
    "grading_service",
    "qbank_service",
    "profile_service",
)


def _import_optional(full_module_name: str):
    try:
        return importlib.import_module(full_module_name)
    except ModuleNotFoundError as exc:
        if exc.name == full_module_name:
            return None
        raise


def build_api_router() -> APIRouter:
    """Assemble /v1 router and register all available milestone routers & handlers."""
    api_router = APIRouter(prefix="/v1")
    for mod in (health, auth, admin, roster, media):
        api_router.include_router(mod.router)

    for module_name in OPTIONAL_ROUTER_MODULES:
        mod = _import_optional(f"backend.app.api.{module_name}")
        if mod is None:
            continue
        sub_router = getattr(mod, "router", None)
        if sub_router is not None:
            api_router.include_router(sub_router)
        register_fn = getattr(mod, "register_handlers", None)
        if callable(register_fn):
            register_fn()

    for svc_name in OPTIONAL_SERVICE_MODULES:
        svc = _import_optional(f"backend.app.services.{svc_name}")
        if svc is None:
            continue
        register_fn = getattr(svc, "register_handlers", None)
        if callable(register_fn):
            register_fn()

    return api_router


router = build_api_router()
