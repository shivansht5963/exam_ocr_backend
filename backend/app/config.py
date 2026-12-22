"""Application configuration loaded from environment / .env."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

_REPO_ROOT = Path(__file__).resolve().parents[2]
_ENV_FILE = _REPO_ROOT / ".env"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=str(_ENV_FILE) if _ENV_FILE.exists() else ".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    # App metadata
    APP_NAME: str = "Exam Management Backend"
    APP_VERSION: str = "0.1.0"
    ENVIRONMENT: str = "development"
    LOG_LEVEL: str = "INFO"

    # Cloud AI (Groq)
    CLOUD_AI_ENABLED: bool = False
    GROQ_API_KEY: str = ""
    GROQ_MODEL: str = "llama-3.3-70b-versatile"

    # Feature flags
    ENABLE_QUESTION_BANKS: bool = True
    ENABLE_HANDWRITING_PROFILES: bool = True

    # Database
    DATABASE_URL: str = "sqlite+aiosqlite:///./local_exam.db"

    # Object storage
    STORAGE_BACKEND: str = "local"  # "local" | "s3"
    LOCAL_STORAGE_DIR: str = "./local_storage"
    STORAGE_SIGNING_SECRET: str = "change-me-local-storage-secret"
    PUBLIC_BASE_URL: str = ""

    # S3 / B2 / R2 settings
    S3_BUCKET: str = "exam-lite-media"
    S3_REGION: str = "us-east-1"
    S3_ENDPOINT_URL: str = ""
    S3_ACCESS_KEY_ID: str = ""
    S3_SECRET_ACCESS_KEY: str = ""

    # Auth & Worker secrets
    JWT_SECRET: str = "change-me-in-production-32-bytes-min"
    JWT_ALGORITHM: str = "HS256"
    ACCESS_TOKEN_EXPIRE_MINUTES: int = 15
    REFRESH_TOKEN_EXPIRE_DAYS: int = 7

    WORKER_TOKEN: str = "dev-worker-token-local"
    WORKER_TOKEN_HASH: str = ""

    # Seed defaults
    SEED_ADMIN_PASSWORD: str = "AdminDemo!2026"
    SEED_TEACHER_PASSWORD: str = "TeacherDemo!2026"
    DEFAULT_RETENTION_DAYS: int = 30
    PRESIGN_TTL_SECONDS: int = 300


@lru_cache
def get_settings() -> Settings:
    return Settings()
