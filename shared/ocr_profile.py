"""The only non-secret OCR settings the launcher may send to a notebook."""
import os
from pydantic import BaseModel, Field, model_validator

BASE_MODEL_ID = "unsloth/Qwen3-VL-8B-Instruct-unsloth-bnb-4bit"
DEFAULT_ADAPTER_ID = "shivanshtiwari907/exam-ocr-8b-model"
ID = r"^[a-zA-Z0-9][a-zA-Z0-9_-]*/[a-zA-Z0-9][a-zA-Z0-9._-]*$"


class OCRProfile(BaseModel):
    OCR_BASE_MODEL: str = Field(BASE_MODEL_ID, pattern=ID, max_length=86)
    OCR_BASE_REVISION: str = Field("", pattern=r"^([0-9a-f]{40})?$")
    OCR_ADAPTER_DATASET: str = Field(DEFAULT_ADAPTER_ID, max_length=95)
    OCR_ADAPTER_SUBDIR: str = Field("", max_length=160)
    OCR_ADAPTER_SHA256: str = Field("", pattern=r"^([0-9a-f]{64})?$")
    OCR_MAX_PIXELS: int = Field(896 * 896, ge=65536, le=4194304)
    OCR_MAX_NEW_TOKENS: int = Field(1024, ge=64, le=4096)
    OCR_STRUCTURED_ANSWERS: bool = False
    OCR_LOAD_4BIT: bool = True
    OCR_ML_COMMIT: str = Field("5e228eed5175bb9cd874d27fb97aad0aac8112dd", pattern=r"^[0-9a-f]{40}$")
    OCR_RUNTIME_KERNEL: str = Field("", max_length=95)
    OCR_RUNTIME_SHA256: str = Field("", pattern=r"^([0-9a-f]{64})?$")
    OCR_IDLE_SECONDS: int = Field(180, ge=30, le=1800)
    OCR_RUN_SECONDS: int = Field(7200, ge=600, le=10800)

    @model_validator(mode="after")
    def safe_manifest(self):
        import re
        if self.OCR_RUNTIME_KERNEL or self.OCR_RUNTIME_SHA256:
            if not (re.fullmatch(r"[a-zA-Z0-9_-]+/[a-zA-Z0-9_-]+", self.OCR_RUNTIME_KERNEL)
                    and self.OCR_RUNTIME_SHA256 and self.OCR_BASE_REVISION):
                raise ValueError("A cached runtime requires a kernel, checksum and pinned base revision.")
        if self.OCR_ADAPTER_DATASET == "off":
            if self.OCR_ADAPTER_SHA256 or self.OCR_ADAPTER_SUBDIR:
                raise ValueError("Clear adapter path and checksum for base-only OCR.")
        elif not re.fullmatch(r"[a-zA-Z0-9_-]+/[a-zA-Z0-9_-]+", self.OCR_ADAPTER_DATASET):
            raise ValueError("Expected an owner/dataset Kaggle handle or off.")
        if self.OCR_ADAPTER_SUBDIR and any(
            not re.fullmatch(r"[a-zA-Z0-9_-][a-zA-Z0-9_.-]*", part)
            for part in self.OCR_ADAPTER_SUBDIR.split("/")
        ):
            raise ValueError("Invalid relative adapter folder.")
        if self.OCR_IDLE_SECONDS >= self.OCR_RUN_SECONDS:
            raise ValueError("Idle timeout must be shorter than the worker lifetime.")
        return self

    @classmethod
    def from_env(cls):
        return cls(**{k: os.environ[k] for k in cls.model_fields if k in os.environ})

    def worker_env(self) -> dict[str, str]:
        return {k: str(getattr(self, k)) for k in OCRProfile.model_fields}
