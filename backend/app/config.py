"""Application configuration loaded from environment / .env."""

from __future__ import annotations

import os
import re
from functools import lru_cache
from pathlib import Path
from typing import Literal
from uuid import UUID

from shared.ocr_profile import OCRProfile
from pydantic import Field, PrivateAttr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

_REPO_ROOT = Path(__file__).resolve().parents[2]
_ENV_FILE = _REPO_ROOT / ".env"


class Settings(BaseSettings, OCRProfile):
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

    # An explicit provider keeps the two credentials and model identifiers separate.
    CLOUD_AI_ENABLED: bool = False
    CLOUD_AI_PROVIDER: Literal["groq", "xai"] = "groq"
    XAI_API_KEY: str = ""
    XAI_MODEL: str = ""
    GROQ_API_KEY: str = ""
    GROQ_MODEL: str = "openai/gpt-oss-20b"

    @property
    def cloud_model(self) -> str:
        return (self.XAI_MODEL if self.CLOUD_AI_PROVIDER == "xai" else self.GROQ_MODEL).strip()

    @property
    def cloud_key(self) -> str:
        return (self.XAI_API_KEY if self.CLOUD_AI_PROVIDER == "xai" else self.GROQ_API_KEY).strip()

    @property
    def cloud_configured(self) -> bool:
        return bool(self.CLOUD_AI_ENABLED and self.cloud_model and self.cloud_key)

    # Feature flags (safe-off rollout defaults)
    ENABLE_QUESTION_BANKS: bool = False
    LOCAL_BANK_PDF: bool = False
    ENABLE_HANDWRITING_PROFILES: bool = False

    # CORS (EXT-08)
    CORS_ALLOW_ORIGINS: str | None = None

    @property
    def cors_allow_origins_list(self) -> list[str]:
        import json

        raw = self.CORS_ALLOW_ORIGINS
        if raw is None:
            env = (getattr(self, "ENVIRONMENT", "development") or "development").strip().lower()
            if env in {"development", "dev", "local", "test"}:
                return [
                    "http://localhost:8081",
                    "http://127.0.0.1:8081",
                    "http://localhost:19006",
                    "http://localhost:4173",
                    "http://127.0.0.1:4173",
                ]
            return []
        if isinstance(raw, list):
            return [str(item).strip() for item in raw if str(item).strip()]
        stripped = str(raw).strip()
        if not stripped:
            return []
        if stripped.startswith("["):
            parsed = json.loads(stripped)
            return [str(item).strip() for item in parsed if str(item).strip()]
        return [part.strip() for part in stripped.split(",") if part.strip()]

    # Database
    DATABASE_URL: str = "sqlite+aiosqlite:///./local_exam.db"

    @field_validator("DATABASE_URL")
    @classmethod
    def async_database_url(cls, value: str) -> str:
        for prefix in ("postgresql://", "postgres://"):
            if value.startswith(prefix):
                return "postgresql+asyncpg://" + value[len(prefix):]
        return value

    _kaggle_verified: bool = PrivateAttr(default=False)

    @property
    def production(self) -> bool:
        return self.ENVIRONMENT.lower() in {"prod", "production"}

    def prepare_kaggle(self) -> bool:
        """Allow a single intact Kaggle token copied as a shell assignment or quoted value."""
        self._kaggle_verified = False
        raw = os.environ.get("KAGGLE_API_TOKEN", "").strip()
        match = re.fullmatch(
            r"""(?:(?:export[ \t]+)?KAGGLE_API_TOKEN[ \t]*=[ \t]*)?(["']?)(KGAT_[0-9a-fA-F]{32})\1""",
            raw,
        )
        if not match:
            return False
        os.environ["KAGGLE_API_TOKEN"] = match[2]
        return True

    @property
    def kaggle_token_configured(self) -> bool:
        # Kaggle SDK reads the process environment directly. Never serialize the token.
        return (not self.production or self._kaggle_verified) and bool(os.environ.get("KAGGLE_API_TOKEN", "").strip())

    @property
    def kaggle_launch_configured(self) -> bool:
        return self.KAGGLE_LAUNCH_ENABLED and self.kaggle_token_configured

    @property
    def kaggle_archive_configured(self) -> bool:
        return self.STORAGE_BACKEND == "kaggle" and self.kaggle_token_configured

    def check_production(self) -> None:
        if self.ENVIRONMENT.lower() not in {"production", "prod"}:
            return
        if not self.DATABASE_URL.startswith("postgresql+asyncpg://"):
            raise RuntimeError("Production requires PostgreSQL")
        for name in ("JWT_SECRET", "WORKER_TOKEN", "STORAGE_SIGNING_SECRET",
                     "SEED_ADMIN_PASSWORD", "SEED_TEACHER_PASSWORD"):
            value = getattr(self, name)
            if value == Settings.model_fields[name].default or len(value) < (12 if name.startswith("SEED_") else 32):
                raise RuntimeError(f"Set a strong, unique production value for {name}")
        if self.STORAGE_BACKEND not in ("kaggle", "s3"):
            raise RuntimeError("Configure persistent storage for production")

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
    OCR_PROVIDER: Literal["kaggle", "huggingface"] = "kaggle"
    HF_TOKEN: str = Field("", repr=False, exclude=True)
    HF_SPACE_ID: str = Field("shivanshtiwari907/folio-handwriting-lab",
                             pattern=r"^[a-zA-Z0-9_-]+/[a-zA-Z0-9_-]+$")
    HF_BASE_REVISION: str = Field("b5b904c3fcdc7541adf2a2bb219b0ed95288c794", pattern=r"^[0-9a-f]{40}$")
    HF_ADAPTER_SHA256: str = Field("0314d6f5288d1de925b05ef982170252b2f9d66e74cd3ba1c096ddaf16b7a9e6",
                                   pattern=r"^[0-9a-f]{64}$")
    HF_LOOPBACK_PORT: int = Field(8000, ge=1, le=65535)
    HF_OCR_TIMEOUT: int = Field(180, ge=30, le=300)
    HF_MAX_CALLS: int = Field(12, ge=1, le=40)
    HF_MIN_SECONDS: int = Field(90, ge=1, le=300)
    HF_ALLOW_KAGGLE_FALLBACK: bool = True

    MODAL_PILOT_URL: str = Field("", pattern=r"^(?:https://[a-z0-9-]+\.modal\.run)?$")
    MODAL_PILOT_EXAM_ID: UUID | None = None
    MODAL_PROXY_KEY: str = Field("", repr=False, exclude=True)
    MODAL_PROXY_SECRET: str = Field("", repr=False, exclude=True)

    @property
    def modal_pilot_configured(self) -> bool:
        return bool(self.MODAL_PILOT_URL and self.MODAL_PILOT_EXAM_ID
                    and self.MODAL_PROXY_KEY and self.MODAL_PROXY_SECRET)

    KAGGLE_LAUNCH_ENABLED: bool = False
    KAGGLE_SESSION_ORIGIN: str = Field("", pattern=r"^(https://[a-zA-Z0-9.-]+)?$")
    RAILWAY_GIT_COMMIT_SHA: str = ""

    # Seed defaults
    SEED_ADMIN_PASSWORD: str = "AdminDemo!2026"
    SEED_TEACHER_PASSWORD: str = "TeacherDemo!2026"
    DEFAULT_RETENTION_DAYS: int = 30
    PRESIGN_TTL_SECONDS: int = 300


@lru_cache
def get_settings() -> Settings:
    return Settings()
