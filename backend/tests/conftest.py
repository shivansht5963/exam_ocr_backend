"""Reusable pytest fixtures for isolated backend API and DB integration tests."""

from __future__ import annotations

import io
from collections.abc import AsyncIterator
from pathlib import Path

import httpx
import pytest
from PIL import Image
from sqlalchemy.ext.asyncio import AsyncSession

from backend.app.config import Settings
from backend.app.main import create_app


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


@pytest.fixture
def test_settings(tmp_path: Path) -> Settings:
    db_file = tmp_path / "test_exam.db"
    storage_dir = tmp_path / "local_storage"
    storage_dir.mkdir(parents=True, exist_ok=True)
    return Settings(
        ENVIRONMENT="test",
        DATABASE_URL=f"sqlite+aiosqlite:///{db_file.as_posix()}",
        STORAGE_BACKEND="local",
        LOCAL_STORAGE_DIR=str(storage_dir),
        STORAGE_SIGNING_SECRET="test-storage-signing-secret-32bytes!",
        JWT_SECRET="test-jwt-secret-key-at-least-32bytes!",
        WORKER_TOKEN="test-worker-token-local",
        CLOUD_AI_ENABLED=False,
        ENABLE_QUESTION_BANKS=True,
        ENABLE_HANDWRITING_PROFILES=True,
        SEED_ADMIN_PASSWORD="AdminDemo!2026",
        SEED_TEACHER_PASSWORD="TeacherDemo!2026",
    )


@pytest.fixture
async def app_instance(test_settings: Settings):
    app = create_app(settings_override=test_settings)
    async with app.router.lifespan_context(app):
        yield app


@pytest.fixture
async def client(app_instance) -> AsyncIterator[httpx.AsyncClient]:
    transport = httpx.ASGITransport(app=app_instance)
    async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as ac:
        yield ac


@pytest.fixture
async def db_session(app_instance) -> AsyncIterator[AsyncSession]:
    async with app_instance.state.session_maker() as session:
        yield session


async def login_user(
    client: httpx.AsyncClient,
    email: str,
    password: str,
    school_slug: str | None = None,
) -> dict:
    payload = {"email": email, "password": password}
    if school_slug:
        payload["school_slug"] = school_slug
    resp = await client.post("/v1/auth/login", json=payload)
    assert resp.status_code == 200, resp.text
    return resp.json()


def auth_headers(token: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {token}"}


@pytest.fixture
async def admin_auth(client: httpx.AsyncClient, test_settings: Settings) -> dict:
    return await login_user(client, "admin@demo.school", test_settings.SEED_ADMIN_PASSWORD)


@pytest.fixture
async def teacher_auth(client: httpx.AsyncClient, test_settings: Settings) -> dict:
    return await login_user(client, "teacher@demo.school", test_settings.SEED_TEACHER_PASSWORD)


def make_png_bytes(width: int = 32, height: int = 32, color: tuple[int, int, int] = (20, 40, 80)) -> bytes:
    buf = io.BytesIO()
    img = Image.new("RGB", (width, height), color=color)
    img.save(buf, format="PNG")
    return buf.getvalue()


def make_jpeg_bytes(width: int = 32, height: int = 32, color: tuple[int, int, int] = (120, 50, 30)) -> bytes:
    buf = io.BytesIO()
    img = Image.new("RGB", (width, height), color=color)
    img.save(buf, format="JPEG")
    return buf.getvalue()


def make_minimal_pdf_bytes() -> bytes:
    return (
        b"%PDF-1.4\n"
        b"1 0 obj << /Type /Catalog /Pages 2 0 R >> endobj\n"
        b"2 0 obj << /Type /Pages /Kids [3 0 R] /Count 1 >> endobj\n"
        b"3 0 obj << /Type /Page /Parent 2 0 R /MediaBox [0 0 200 200] >> endobj\n"
        b"xref\n0 4\n0000000000 65535 f \n"
        b"trailer << /Size 4 /Root 1 0 R >>\nstartxref\n0\n%%EOF\n"
    )
