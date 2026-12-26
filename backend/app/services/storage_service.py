"""Object storage backends (Local + S3 + Kaggle helper), two-stage upload verification, and retention purge."""

from __future__ import annotations

import hashlib
import io
import json
from abc import ABC, abstractmethod
from collections.abc import Iterator
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any
from uuid import UUID

import boto3
from botocore.config import Config as BotoConfig
from botocore.exceptions import ClientError
from PIL import Image, UnidentifiedImageError
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from backend.app.config import Settings, get_settings
from backend.app.core.errors import AppError
from backend.app.core.security import sign_storage_token
from backend.app.db.models import (
    AIJob,
    BankFile,
    ExamVersion,
    MediaObject,
    School,
    SubmissionPage,
    Teacher,
)
from backend.app.services.audit_service import write_audit_log
from shared.schemas import (
    JobStatus,
    MediaLifecycleState,
    MediaPurpose,
    MediaVerifyResultPayload,
    TargetQueue,
    TaskKind,
    UserRole,
)

MAX_IMAGE_BYTES = 10 * 1024 * 1024  # 10 MB
MAX_PDF_BYTES = 25 * 1024 * 1024  # 25 MB
MAX_IMAGE_PIXELS = 40_000_000
STREAM_CHUNK_BYTES = 65_536  # 64 KB

ALLOWED_MIME_EXTENSIONS: dict[str, str] = {
    "image/jpeg": "jpg",
    "image/png": "png",
    "application/pdf": "pdf",
}

_JPEG_MAGIC = b"\xff\xd8\xff"
_PNG_MAGIC = b"\x89PNG\r\n\x1a\n"
_PDF_MAGIC = b"%PDF-"


class StorageBackend(ABC):
    """Abstract adapter over local disk and S3-compatible object storage."""

    bucket_name: str = "local"

    @abstractmethod
    def put_bytes(
        self,
        key: str,
        data: bytes,
        content_type: str = "application/octet-stream",
    ) -> None:
        """Store raw bytes at key."""

    @abstractmethod
    def get_bytes(self, key: str) -> bytes:
        """Read all bytes at key."""

    @abstractmethod
    def iter_chunks(self, key: str, chunk_size: int = STREAM_CHUNK_BYTES) -> Iterator[bytes]:
        """Stream object bytes in bounded chunks."""

    @abstractmethod
    def copy_object(
        self,
        src_key: str,
        dst_key: str,
        content_type: str = "application/octet-stream",
    ) -> None:
        """Copy an existing object to dst_key."""

    @abstractmethod
    def delete_object(self, key: str) -> None:
        """Delete an object if present."""

    @abstractmethod
    def exists(self, key: str) -> bool:
        """Return True if object exists."""

    @abstractmethod
    def presign_put(
        self,
        key: str,
        content_type: str,
        max_bytes: int,
        expires_in: int = 300,
    ) -> str:
        """Generate a short-lived signed PUT URL."""

    @abstractmethod
    def presign_get(self, key: str, expires_in: int = 300) -> str:
        """Generate a short-lived signed GET URL."""

    def presign_review(self, key: str, expires_in: int = 300) -> str:
        """Read-only preview URL for the teacher review screen."""
        return self.presign_get(key, expires_in=expires_in)


class LocalObjectStorageBackend(StorageBackend):
    """Local filesystem storage using HMAC-SHA256 signed /v1/storage/local/{token} URLs."""

    def __init__(
        self,
        root_dir: str | Path,
        signing_secret: str,
        public_base_url: str = "",
        bucket_name: str = "local",
    ) -> None:
        self.root = Path(root_dir).resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self.signing_secret = signing_secret
        self.public_base_url = public_base_url.rstrip("/")
        self.bucket_name = bucket_name

    def resolve_safe(self, key: str) -> Path:
        """Resolve an object key safely under self.root, blocking path traversal."""
        if not key or key.startswith("/") or key.startswith("\\"):
            raise AppError(403, "INVALID_STORAGE_PATH", "Invalid object key.")
        normalized = key.replace("\\", "/")
        parts = [p for p in normalized.split("/") if p != ""]
        if any(p in {".", ".."} for p in parts):
            raise AppError(403, "INVALID_STORAGE_PATH", "Path traversal is forbidden.")
        candidate = (self.root / normalized).resolve()
        try:
            candidate.relative_to(self.root)
        except ValueError as exc:
            raise AppError(403, "INVALID_STORAGE_PATH", "Escaping storage root is forbidden.") from exc
        return candidate

    def put_bytes(
        self,
        key: str,
        data: bytes,
        content_type: str = "application/octet-stream",
    ) -> None:
        target = self.resolve_safe(key)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)

    def get_bytes(self, key: str) -> bytes:
        target = self.resolve_safe(key)
        if not target.is_file():
            raise AppError(404, "STORAGE_OBJECT_NOT_FOUND", "Stored object not found.")
        return target.read_bytes()

    def iter_chunks(self, key: str, chunk_size: int = STREAM_CHUNK_BYTES) -> Iterator[bytes]:
        target = self.resolve_safe(key)
        if not target.is_file():
            raise AppError(404, "STORAGE_OBJECT_NOT_FOUND", "Stored object not found.")
        with open(target, "rb") as fh:
            while True:
                chunk = fh.read(chunk_size)
                if not chunk:
                    break
                yield chunk

    def copy_object(
        self,
        src_key: str,
        dst_key: str,
        content_type: str = "application/octet-stream",
    ) -> None:
        src = self.resolve_safe(src_key)
        dst = self.resolve_safe(dst_key)
        if not src.is_file():
            raise AppError(404, "STORAGE_OBJECT_NOT_FOUND", "Source object not found.")
        dst.parent.mkdir(parents=True, exist_ok=True)
        with open(src, "rb") as rfh, open(dst, "wb") as wfh:
            while True:
                buf = rfh.read(STREAM_CHUNK_BYTES)
                if not buf:
                    break
                wfh.write(buf)

    def delete_object(self, key: str) -> None:
        target = self.resolve_safe(key)
        if target.is_file():
            target.unlink()

    def exists(self, key: str) -> bool:
        try:
            target = self.resolve_safe(key)
        except AppError:
            return False
        return target.is_file()

    def _build_url(self, token: str) -> str:
        path = f"/v1/storage/local/{token}"
        if self.public_base_url:
            return f"{self.public_base_url}{path}"
        return path

    def presign_put(
        self,
        key: str,
        content_type: str,
        max_bytes: int,
        expires_in: int = 300,
    ) -> str:
        self.resolve_safe(key)
        exp = int((datetime.now(timezone.utc) + timedelta(seconds=expires_in)).timestamp())
        token = sign_storage_token(
            {
                "bucket": self.bucket_name,
                "key": key,
                "op": "PUT",
                "exp": exp,
                "content_type": content_type,
                "max_bytes": max_bytes,
            },
            self.signing_secret,
        )
        return self._build_url(token)

    def presign_get(self, key: str, expires_in: int = 300) -> str:
        self.resolve_safe(key)
        exp = int((datetime.now(timezone.utc) + timedelta(seconds=expires_in)).timestamp())
        return self._signed_read(key, exp)

    def presign_review(self, key: str, expires_in: int = 300) -> str:
        # Avoid restarting an in-flight page download with each 2.5 s status poll.
        # Round down so no preview outlives the configured lifetime.
        self.resolve_safe(key)
        now = int(datetime.now(timezone.utc).timestamp())
        interval = max(1, min(60, expires_in // 4))
        return self._signed_read(key, now - now % interval + expires_in)

    def _signed_read(self, key: str, exp: int) -> str:
        token = sign_storage_token(
            {
                "bucket": self.bucket_name,
                "key": key,
                "op": "GET",
                "exp": exp,
            },
            self.signing_secret,
        )
        return self._build_url(token)


class S3StorageBackend(StorageBackend):
    """S3-compatible (Backblaze B2 / Cloudflare R2 / AWS S3) backend using boto3 S3v4."""

    def __init__(
        self,
        *,
        bucket: str,
        region: str = "us-east-1",
        endpoint_url: str = "",
        access_key_id: str = "",
        secret_access_key: str = "",
    ) -> None:
        self.bucket_name = bucket
        client_kwargs: dict[str, Any] = {
            "region_name": region,
            "config": BotoConfig(signature_version="s3v4"),
        }
        if endpoint_url:
            client_kwargs["endpoint_url"] = endpoint_url
        if access_key_id and secret_access_key:
            client_kwargs["aws_access_key_id"] = access_key_id
            client_kwargs["aws_secret_access_key"] = secret_access_key
        self._client = boto3.client("s3", **client_kwargs)

    def put_bytes(
        self,
        key: str,
        data: bytes,
        content_type: str = "application/octet-stream",
    ) -> None:
        self._client.put_object(
            Bucket=self.bucket_name,
            Key=key,
            Body=data,
            ContentType=content_type,
        )

    def get_bytes(self, key: str) -> bytes:
        try:
            resp = self._client.get_object(Bucket=self.bucket_name, Key=key)
        except ClientError as exc:
            raise AppError(404, "STORAGE_OBJECT_NOT_FOUND", "Stored object not found.") from exc
        return resp["Body"].read()

    def iter_chunks(self, key: str, chunk_size: int = STREAM_CHUNK_BYTES) -> Iterator[bytes]:
        try:
            resp = self._client.get_object(Bucket=self.bucket_name, Key=key)
        except ClientError as exc:
            raise AppError(404, "STORAGE_OBJECT_NOT_FOUND", "Stored object not found.") from exc
        body = resp["Body"]
        try:
            for chunk in body.iter_chunks(chunk_size=chunk_size):
                if chunk:
                    yield chunk
        finally:
            body.close()

    def copy_object(
        self,
        src_key: str,
        dst_key: str,
        content_type: str = "application/octet-stream",
    ) -> None:
        self._client.copy_object(
            Bucket=self.bucket_name,
            CopySource={"Bucket": self.bucket_name, "Key": src_key},
            Key=dst_key,
            ContentType=content_type,
            MetadataDirective="REPLACE",
        )

    def delete_object(self, key: str) -> None:
        self._client.delete_object(Bucket=self.bucket_name, Key=key)

    def exists(self, key: str) -> bool:
        try:
            self._client.head_object(Bucket=self.bucket_name, Key=key)
            return True
        except ClientError:
            return False

    def presign_put(
        self,
        key: str,
        content_type: str,
        max_bytes: int,
        expires_in: int = 300,
    ) -> str:
        return self._client.generate_presigned_url(
            "put_object",
            Params={
                "Bucket": self.bucket_name,
                "Key": key,
                "ContentType": content_type,
            },
            ExpiresIn=expires_in,
        )

    def presign_get(self, key: str, expires_in: int = 300) -> str:
        return self._client.generate_presigned_url(
            "get_object",
            Params={"Bucket": self.bucket_name, "Key": key},
            ExpiresIn=expires_in,
        )


class KaggleDatasetStorageHelper:
    """Lightweight helper writing Kaggle-compatible dataset-metadata.json export bundles."""

    @staticmethod
    def build_dataset_metadata(
        dataset_slug: str,
        *,
        title: str = "Exam OCR Handwriting Export",
        licenses: list[dict[str, str]] | None = None,
    ) -> dict[str, Any]:
        if "/" not in dataset_slug:
            raise ValueError(f"dataset_slug must be '<username>/<slug>', got {dataset_slug!r}")
        return {
            "title": title,
            "id": dataset_slug,
            "licenses": licenses or [{"name": "other"}],
        }

    @staticmethod
    def write_bundle_metadata(
        bundle_dir: str | Path,
        dataset_slug: str,
        *,
        title: str = "Exam OCR Handwriting Export",
    ) -> Path:
        root = Path(bundle_dir)
        root.mkdir(parents=True, exist_ok=True)
        meta = KaggleDatasetStorageHelper.build_dataset_metadata(dataset_slug, title=title)
        meta_path = root / "dataset-metadata.json"
        meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
        return meta_path


def get_storage_backend(settings: Settings | None = None) -> StorageBackend:
    """Instantiate configured StorageBackend (local disk or S3)."""
    cfg = settings or get_settings()
    if cfg.STORAGE_BACKEND.strip().lower() == "kaggle":
        from backend.app.services.kaggle_storage import KaggleStorage
        return KaggleStorage(cfg)
    if cfg.STORAGE_BACKEND.strip().lower() == "s3":
        return S3StorageBackend(
            bucket=cfg.S3_BUCKET,
            region=cfg.S3_REGION,
            endpoint_url=cfg.S3_ENDPOINT_URL,
            access_key_id=cfg.S3_ACCESS_KEY_ID,
            secret_access_key=cfg.S3_SECRET_ACCESS_KEY,
        )
    return LocalObjectStorageBackend(
        root_dir=cfg.LOCAL_STORAGE_DIR,
        signing_secret=cfg.STORAGE_SIGNING_SECRET,
        public_base_url=cfg.PUBLIC_BASE_URL,
    )


def _max_bytes_for_mime(mime_type: str) -> int:
    mime = mime_type.strip().lower()
    if mime in {"image/jpeg", "image/png"}:
        return MAX_IMAGE_BYTES
    if mime == "application/pdf":
        return MAX_PDF_BYTES
    raise AppError(
        422,
        "UNSUPPORTED_MEDIA_TYPE",
        f"Unsupported mime_type {mime_type!r}. Allowed: image/jpeg, image/png, application/pdf.",
    )


async def presign_upload(
    session: AsyncSession,
    storage: StorageBackend,
    *,
    school_id: UUID,
    teacher: Teacher,
    purpose: MediaPurpose,
    mime_type: str,
    size_bytes: int,
    settings: Settings,
    request_id: str,
) -> tuple[MediaObject, str, datetime]:
    """Validate upload bounds and create PENDING_PUT MediaObject + 5-min staging URL."""
    mime = mime_type.strip().lower()
    max_bytes = _max_bytes_for_mime(mime)
    if size_bytes > max_bytes:
        raise AppError(
            413,
            "PAYLOAD_TOO_LARGE",
            f"Declared size {size_bytes} exceeds limit of {max_bytes} bytes for {mime}.",
        )

    school = await session.scalar(select(School).where(School.id == school_id))
    retention_days = school.retention_days if school else settings.DEFAULT_RETENTION_DAYS
    now = datetime.now(timezone.utc)

    media = MediaObject(
        school_id=school_id,
        owner_teacher_id=teacher.id,
        purpose=purpose,
        bucket=storage.bucket_name,
        staging_key="staging/pending",
        claimed_size_bytes=size_bytes,
        mime_type=mime,
        lifecycle_state=MediaLifecycleState.PENDING_PUT,
        retention_until=now + timedelta(days=retention_days),
    )
    session.add(media)
    await session.flush()

    media.staging_key = f"staging/{media.id}"
    ttl = settings.PRESIGN_TTL_SECONDS
    expires_at = now + timedelta(seconds=ttl)
    upload_url = storage.presign_put(
        media.staging_key,
        content_type=mime,
        max_bytes=max_bytes,
        expires_in=ttl,
    )

    await write_audit_log(
        session,
        school_id=school_id,
        actor_type="TEACHER",
        actor_id=teacher.id,
        action="MEDIA_PRESIGN",
        resource_type="media_objects",
        resource_id=media.id,
        request_id=request_id,
        metadata={"purpose": purpose.value, "mime_type": mime, "claimed_size_bytes": size_bytes},
    )
    await session.commit()
    return media, upload_url, expires_at


async def verify_and_seal_image_upload(
    session: AsyncSession,
    storage: StorageBackend,
    media: MediaObject,
    *,
    actor_id: UUID,
    request_id: str,
) -> tuple[MediaObject, list[str]]:
    """Stream staging image in 64 KB chunks, validate magic+PIL+size+pixels, dedup, and seal."""
    warnings: list[str] = []
    if not storage.exists(media.staging_key):
        media.lifecycle_state = MediaLifecycleState.REJECTED
        media.rejection_code = "STAGING_OBJECT_MISSING"
        await session.commit()
        raise AppError(422, "STAGING_OBJECT_MISSING", "Uploaded file was not found in staging.")

    hasher = hashlib.sha256()
    buf = bytearray()
    total_bytes = 0
    too_large = False

    chunk_iter = storage.iter_chunks(media.staging_key, chunk_size=STREAM_CHUNK_BYTES)
    try:
        for chunk in chunk_iter:
            total_bytes += len(chunk)
            if total_bytes > MAX_IMAGE_BYTES:
                too_large = True
                break
            hasher.update(chunk)
            buf.extend(chunk)
    finally:
        close_fn = getattr(chunk_iter, "close", None)
        if callable(close_fn):
            close_fn()

    if too_large:
        storage.delete_object(media.staging_key)
        media.lifecycle_state = MediaLifecycleState.REJECTED
        media.rejection_code = "FILE_TOO_LARGE"
        await write_audit_log(
            session,
            school_id=media.school_id,
            actor_type="SYSTEM",
            actor_id=actor_id,
            action="MEDIA_REJECTED",
            resource_type="media_objects",
            resource_id=media.id,
            reason="FILE_TOO_LARGE",
            request_id=request_id,
        )
        await session.commit()
        raise AppError(
            413,
            "PAYLOAD_TOO_LARGE",
            f"Uploaded image exceeds {MAX_IMAGE_BYTES} bytes.",
        )

    raw_bytes = bytes(buf)
    if total_bytes == 0:
        storage.delete_object(media.staging_key)
        media.lifecycle_state = MediaLifecycleState.REJECTED
        media.rejection_code = "EMPTY_FILE"
        await session.commit()
        raise AppError(422, "EMPTY_FILE", "Uploaded image is empty.")

    # Check magic bytes against declared MIME
    expected_magic = _JPEG_MAGIC if media.mime_type == "image/jpeg" else _PNG_MAGIC
    expected_pil_format = "JPEG" if media.mime_type == "image/jpeg" else "PNG"
    if not raw_bytes.startswith(expected_magic):
        storage.delete_object(media.staging_key)
        media.lifecycle_state = MediaLifecycleState.REJECTED
        media.rejection_code = "SPOOFED_MAGIC_BYTES"
        await write_audit_log(
            session,
            school_id=media.school_id,
            actor_type="SYSTEM",
            actor_id=actor_id,
            action="MEDIA_REJECTED",
            resource_type="media_objects",
            resource_id=media.id,
            reason="SPOOFED_MAGIC_BYTES",
            request_id=request_id,
        )
        await session.commit()
        raise AppError(
            422,
            "SPOOFED_MAGIC_BYTES",
            f"File header does not match declared mime_type {media.mime_type}.",
        )

    old_max_pixels = Image.MAX_IMAGE_PIXELS
    Image.MAX_IMAGE_PIXELS = MAX_IMAGE_PIXELS
    try:
        with Image.open(io.BytesIO(raw_bytes)) as img:
            if img.format != expected_pil_format:
                raise ValueError(f"Format mismatch: {img.format}")
            img.verify()
        with Image.open(io.BytesIO(raw_bytes)) as img2:
            width_px, height_px = img2.size
            if width_px <= 0 or height_px <= 0 or (width_px * height_px) > MAX_IMAGE_PIXELS:
                raise ValueError("Image pixel dimensions out of bounds")
    except (UnidentifiedImageError, Image.DecompressionBombError, ValueError, OSError) as exc:
        storage.delete_object(media.staging_key)
        media.lifecycle_state = MediaLifecycleState.REJECTED
        media.rejection_code = "CORRUPT_OR_OVERSIZED_IMAGE"
        await write_audit_log(
            session,
            school_id=media.school_id,
            actor_type="SYSTEM",
            actor_id=actor_id,
            action="MEDIA_REJECTED",
            resource_type="media_objects",
            resource_id=media.id,
            reason="CORRUPT_OR_OVERSIZED_IMAGE",
            request_id=request_id,
        )
        await session.commit()
        raise AppError(
            422,
            "INVALID_IMAGE",
            "Uploaded file failed image verification.",
        ) from exc
    finally:
        Image.MAX_IMAGE_PIXELS = old_max_pixels

    sha256_hex = hasher.hexdigest()
    existing_match = await session.scalar(
        select(MediaObject)
        .where(
            MediaObject.school_id == media.school_id,
            MediaObject.owner_teacher_id == media.owner_teacher_id,
            MediaObject.purpose == media.purpose,
            MediaObject.verified_sha256 == sha256_hex,
            MediaObject.lifecycle_state == MediaLifecycleState.READY,
            MediaObject.id != media.id,
        )
        .limit(1)
    )
    if existing_match is not None:
        media.canonical_media_id = existing_match.id
        warnings.append("DUPLICATE_UPLOAD_DETECTED")

    ext = ALLOWED_MIME_EXTENSIONS[media.mime_type]
    final_key = f"final/{media.school_id}/{media.purpose.value}/{media.id}.{ext}"
    storage.put_bytes(final_key, raw_bytes, content_type=media.mime_type)
    storage.delete_object(media.staging_key)

    now = datetime.now(timezone.utc)
    media.verified_size_bytes = total_bytes
    media.verified_sha256 = sha256_hex
    media.width_px = width_px
    media.height_px = height_px
    media.final_key = final_key
    media.lifecycle_state = MediaLifecycleState.READY
    media.verified_at = now

    await write_audit_log(
        session,
        school_id=media.school_id,
        actor_type="TEACHER",
        actor_id=actor_id,
        action="MEDIA_VERIFIED",
        resource_type="media_objects",
        resource_id=media.id,
        request_id=request_id,
        metadata={
            "verified_size_bytes": total_bytes,
            "dedup_canonical_id": str(media.canonical_media_id)
            if media.canonical_media_id
            else None,
        },
    )
    await session.commit()
    return media, warnings


async def _enqueue_verify_media_job(
    session: AsyncSession,
    media: MediaObject,
) -> AIJob:
    """Create (or return existing) VERIFY_MEDIA CPU_LOCAL job for a PDF upload."""
    idemp_key = f"verify_media:{media.id}"
    existing = await session.scalar(
        select(AIJob).where(
            AIJob.school_id == media.school_id,
            AIJob.idempotency_key == idemp_key,
        )
    )
    if existing is not None:
        return existing

    job = AIJob(
        school_id=media.school_id,
        kind=TaskKind.VERIFY_MEDIA,
        target_queue=TargetQueue.CPU_LOCAL,
        priority=10,
        status=JobStatus.QUEUED,
        max_attempts=3,
        idempotency_key=idemp_key,
        target_entity_type="media_objects",
        target_entity_id=media.id,
        target_revision=1,
        payload_json={
            "media_id": str(media.id),
            "staging_key": media.staging_key,
            "purpose": media.purpose.value,
            "mime_type": media.mime_type,
            "final_key": f"final/{media.school_id}/{media.purpose.value}/{media.id}.pdf",
        },
    )
    session.add(job)
    await session.flush()
    return job


async def confirm_upload(
    session: AsyncSession,
    storage: StorageBackend,
    *,
    school_id: UUID,
    teacher: Teacher,
    media_id: UUID,
    request_id: str,
    local_bank_pdf: bool = False,
) -> tuple[int, MediaObject, UUID | None, list[str]]:
    """Verify an uploaded image inline (200) or enqueue PDF verification (202)."""
    media = await session.scalar(
        select(MediaObject).where(
            MediaObject.school_id == school_id,
            MediaObject.id == media_id,
        ).with_for_update()
    )
    if media is None:
        raise AppError(404, "MEDIA_NOT_FOUND", "Media object not found.")
    if media.owner_teacher_id != teacher.id and teacher.role != UserRole.SCHOOL_ADMIN:
        raise AppError(403, "MEDIA_ACCESS_DENIED", "You do not own this upload.")

    # State-idempotent replay guard
    if media.lifecycle_state == MediaLifecycleState.READY:
        warnings = ["DUPLICATE_UPLOAD_DETECTED"] if media.canonical_media_id else []
        return 200, media, None, warnings

    if media.lifecycle_state == MediaLifecycleState.VERIFYING:
        existing_job = await session.scalar(
            select(AIJob).where(
                AIJob.school_id == school_id,
                AIJob.idempotency_key == f"verify_media:{media.id}",
            )
        )
        return 202, media, (existing_job.id if existing_job else None), []

    if media.lifecycle_state == MediaLifecycleState.REJECTED:
        code = media.rejection_code or "INVALID_MEDIA"
        status_code = 413 if code == "FILE_TOO_LARGE" else 422
        raise AppError(status_code, code, f"Upload was previously rejected ({code}).")

    if media.lifecycle_state in {MediaLifecycleState.EXPIRED, MediaLifecycleState.PURGED}:
        raise AppError(410, "MEDIA_EXPIRED", "Media upload has expired or been purged.")

    if media.mime_type in {"image/jpeg", "image/png"}:
        sealed, warnings = await verify_and_seal_image_upload(
            session,
            storage,
            media,
            actor_id=teacher.id,
            request_id=request_id,
        )
        return 200, sealed, None, warnings

    if local_bank_pdf and media.purpose == MediaPurpose.QUESTION_BANK_FILE and media.mime_type == "application/pdf":
        from backend.app.services.bank_pdf import seal_bank_pdf
        await seal_bank_pdf(session, storage, media, teacher.id, request_id)
        return 200, media, None, []

    # PDF path: check staging presence & basic header/size guard before queuing CPU job
    if not storage.exists(media.staging_key):
        media.lifecycle_state = MediaLifecycleState.REJECTED
        media.rejection_code = "STAGING_OBJECT_MISSING"
        await session.commit()
        raise AppError(422, "STAGING_OBJECT_MISSING", "Uploaded PDF not found in staging.")

    total_bytes = 0
    first_chunk = b""
    too_large = False
    chunk_iter = storage.iter_chunks(media.staging_key, chunk_size=STREAM_CHUNK_BYTES)
    try:
        for chunk in chunk_iter:
            if not first_chunk:
                first_chunk = chunk
            total_bytes += len(chunk)
            if total_bytes > MAX_PDF_BYTES:
                too_large = True
                break
    finally:
        close_fn = getattr(chunk_iter, "close", None)
        if callable(close_fn):
            close_fn()

    if too_large:
        storage.delete_object(media.staging_key)
        media.lifecycle_state = MediaLifecycleState.REJECTED
        media.rejection_code = "FILE_TOO_LARGE"
        await session.commit()
        raise AppError(
            413,
            "PAYLOAD_TOO_LARGE",
            f"Uploaded PDF exceeds {MAX_PDF_BYTES} bytes.",
        )

    if total_bytes == 0 or not first_chunk.lstrip().startswith(_PDF_MAGIC):
        storage.delete_object(media.staging_key)
        media.lifecycle_state = MediaLifecycleState.REJECTED
        media.rejection_code = "SPOOFED_MAGIC_BYTES"
        await session.commit()
        raise AppError(422, "SPOOFED_MAGIC_BYTES", "Uploaded file is not a valid PDF.")

    media.lifecycle_state = MediaLifecycleState.VERIFYING
    job = await _enqueue_verify_media_job(session, media)
    await write_audit_log(
        session,
        school_id=school_id,
        actor_type="TEACHER",
        actor_id=teacher.id,
        action="MEDIA_VERIFY_QUEUED",
        resource_type="media_objects",
        resource_id=media.id,
        request_id=request_id,
        metadata={"job_id": str(job.id)},
    )
    await session.commit()
    return 202, media, job.id, []


async def handle_verify_media_result(
    session: AsyncSession,
    job: AIJob,
    output: dict[str, Any],
    storage: StorageBackend | None = None,
) -> MediaObject:
    """Job result handler for VERIFY_MEDIA: seals PDF media_object as READY and deletes staging."""
    payload = MediaVerifyResultPayload.model_validate(output)
    media = await session.scalar(
        select(MediaObject).where(
            MediaObject.school_id == job.school_id,
            MediaObject.id == payload.media_id,
        )
    )
    if media is None:
        raise AppError(404, "MEDIA_NOT_FOUND", "Target media_object not found.")

    expected_final = f"final/{media.school_id}/{media.purpose.value}/{media.id}.pdf"
    final_key = payload.final_key or expected_final
    if not final_key.startswith(f"final/{media.school_id}/"):
        final_key = expected_final

    store = storage or get_storage_backend()
    if store.exists(media.staging_key):
        store.delete_object(media.staging_key)

    media.verified_size_bytes = payload.verified_size_bytes
    media.verified_sha256 = payload.verified_sha256
    media.mime_type = payload.mime_type
    media.width_px = payload.width_px
    media.height_px = payload.height_px
    media.page_count = payload.page_count
    media.final_key = final_key
    media.lifecycle_state = MediaLifecycleState.READY
    media.verified_at = datetime.now(timezone.utc)

    await write_audit_log(
        session,
        school_id=media.school_id,
        actor_type="WORKER",
        actor_id=job.worker_id,
        action="MEDIA_VERIFIED_BY_WORKER",
        resource_type="media_objects",
        resource_id=media.id,
        request_id=f"job:{job.id}",
        metadata={"page_count": payload.page_count},
    )
    return media


async def handle_verify_media_fail(
    session: AsyncSession,
    job: AIJob,
    error_code: str,
    error_message: str,
    storage: StorageBackend | None = None,
) -> MediaObject | None:
    """Job failure handler for VERIFY_MEDIA: marks REJECTED and removes staging object."""
    media = await session.scalar(
        select(MediaObject).where(
            MediaObject.school_id == job.school_id,
            MediaObject.id == job.target_entity_id,
        )
    )
    if media is None:
        return None

    store = storage or get_storage_backend()
    if store.exists(media.staging_key):
        store.delete_object(media.staging_key)

    media.lifecycle_state = MediaLifecycleState.REJECTED
    media.rejection_code = (error_code or "VERIFY_FAILED")[:128]
    await write_audit_log(
        session,
        school_id=media.school_id,
        actor_type="WORKER",
        actor_id=job.worker_id,
        action="MEDIA_REJECTED_BY_WORKER",
        resource_type="media_objects",
        resource_id=media.id,
        reason=media.rejection_code,
        request_id=f"job:{job.id}",
    )
    return media


async def get_media_access_url(
    session: AsyncSession,
    storage: StorageBackend,
    *,
    school_id: UUID,
    teacher: Teacher,
    media_id: UUID,
    settings: Settings,
) -> tuple[MediaObject, str, datetime]:
    """Return short-lived signed download URL after verifying school, ownership/class, and READY."""
    media = await session.scalar(
        select(MediaObject).where(
            MediaObject.school_id == school_id,
            MediaObject.id == media_id,
        )
    )
    if media is None:
        raise AppError(404, "MEDIA_NOT_FOUND", "Media object not found.")

    if media.owner_teacher_id != teacher.id:
        # Check if teacher is assigned to a class whose submission references this media
        from backend.app.db.models import Exam, Submission, TeacherClass

        assigned_match = await session.scalar(
            select(SubmissionPage.id)
            .join(
                Submission,
                (Submission.school_id == SubmissionPage.school_id)
                & (Submission.id == SubmissionPage.submission_id),
            )
            .join(
                Exam,
                (Exam.school_id == Submission.school_id) & (Exam.id == Submission.exam_id),
            )
            .join(
                TeacherClass,
                (TeacherClass.school_id == Exam.school_id)
                & (TeacherClass.class_id == Exam.class_id),
            )
            .where(
                SubmissionPage.school_id == school_id,
                TeacherClass.teacher_id == teacher.id,
                (SubmissionPage.raw_media_id == media_id)
                | (SubmissionPage.clean_media_id == media_id),
            )
            .limit(1)
        )
        if assigned_match is None:
            raise AppError(403, "MEDIA_ACCESS_DENIED", "You do not have access to this media.")

    if media.lifecycle_state != MediaLifecycleState.READY or not media.final_key:
        raise AppError(
            409,
            "MEDIA_NOT_READY",
            f"Media is in state {media.lifecycle_state.value} and cannot be accessed.",
        )

    ttl = settings.PRESIGN_TTL_SECONDS
    expires_at = datetime.now(timezone.utc) + timedelta(seconds=ttl)
    access_url = storage.presign_get(media.final_key, expires_in=ttl)
    return media, access_url, expires_at


async def delete_media_object(
    session: AsyncSession,
    storage: StorageBackend,
    *,
    school_id: UUID,
    teacher: Teacher,
    media_id: UUID,
    request_id: str,
) -> MediaObject:
    """Delete a media object if not referenced by published exams/submissions/banks."""
    media = await session.scalar(
        select(MediaObject).where(
            MediaObject.school_id == school_id,
            MediaObject.id == media_id,
        )
    )
    if media is None:
        raise AppError(404, "MEDIA_NOT_FOUND", "Media object not found.")
    if media.owner_teacher_id != teacher.id and teacher.role != UserRole.SCHOOL_ADMIN:
        raise AppError(403, "MEDIA_ACCESS_DENIED", "You do not own this media.")

    exam_ref = await session.scalar(
        select(ExamVersion.id)
        .where(
            ExamVersion.school_id == school_id,
            (ExamVersion.student_pdf_media_id == media_id)
            | (ExamVersion.teacher_key_pdf_media_id == media_id),
        )
        .limit(1)
    )
    sub_ref = await session.scalar(
        select(SubmissionPage.id)
        .where(
            SubmissionPage.school_id == school_id,
            (SubmissionPage.raw_media_id == media_id)
            | (SubmissionPage.clean_media_id == media_id),
        )
        .limit(1)
    )
    bank_ref = await session.scalar(
        select(BankFile.id)
        .where(BankFile.school_id == school_id, BankFile.media_id == media_id)
        .limit(1)
    )
    if exam_ref is not None or sub_ref is not None or bank_ref is not None:
        raise AppError(
            409,
            "MEDIA_IN_USE",
            "Media is referenced by an exam, submission, or question bank.",
        )

    storage.delete_object(media.staging_key)
    if media.final_key:
        storage.delete_object(media.final_key)
    media.lifecycle_state = MediaLifecycleState.PURGED
    media.purged_at = datetime.now(timezone.utc)

    await write_audit_log(
        session,
        school_id=school_id,
        actor_type="TEACHER",
        actor_id=teacher.id,
        action="MEDIA_DELETED",
        resource_type="media_objects",
        resource_id=media.id,
        request_id=request_id,
    )
    await session.commit()
    return media


async def purge_expired_media_and_staging(
    session: AsyncSession,
    storage: StorageBackend,
    *,
    school_id: UUID | None = None,
    now: datetime | None = None,
    actor_id: UUID | None = None,
    request_id: str = "retention-purge",
    reason: str = "Scheduled staging and retention purge",
) -> dict[str, int]:
    """Purge >24h staging uploads, rejected files, and >retention_days expired final objects."""
    current = now or datetime.now(timezone.utc)
    staging_cutoff = current - timedelta(hours=24)

    def _scope(stmt: Any) -> Any:
        if school_id is not None:
            return stmt.where(MediaObject.school_id == school_id)
        return stmt

    expired_staging_count = 0
    purged_rejected_count = 0
    purged_retention_count = 0
    deleted_storage_objects = 0

    # 1. >24h PENDING_PUT or VERIFYING -> EXPIRED, delete staging object
    staging_rows = (
        await session.scalars(
            _scope(
                select(MediaObject).where(
                    MediaObject.lifecycle_state.in_(
                        [MediaLifecycleState.PENDING_PUT, MediaLifecycleState.VERIFYING]
                    ),
                    MediaObject.created_at < staging_cutoff,
                )
            )
        )
    ).all()
    for media in staging_rows:
        if storage.exists(media.staging_key):
            storage.delete_object(media.staging_key)
            deleted_storage_objects += 1
        media.lifecycle_state = MediaLifecycleState.EXPIRED
        expired_staging_count += 1
        await write_audit_log(
            session,
            school_id=media.school_id,
            actor_type="TEACHER" if actor_id else "SYSTEM",
            actor_id=actor_id,
            action="MEDIA_STAGING_EXPIRED",
            resource_type="media_objects",
            resource_id=media.id,
            reason=reason,
            request_id=request_id,
        )

    # 2. REJECTED -> delete any residual staging/final objects and mark PURGED
    rejected_rows = (
        await session.scalars(
            _scope(
                select(MediaObject).where(
                    MediaObject.lifecycle_state == MediaLifecycleState.REJECTED
                )
            )
        )
    ).all()
    for media in rejected_rows:
        if storage.exists(media.staging_key):
            storage.delete_object(media.staging_key)
            deleted_storage_objects += 1
        if media.final_key and storage.exists(media.final_key):
            storage.delete_object(media.final_key)
            deleted_storage_objects += 1
        media.lifecycle_state = MediaLifecycleState.PURGED
        media.purged_at = current
        purged_rejected_count += 1
        await write_audit_log(
            session,
            school_id=media.school_id,
            actor_type="TEACHER" if actor_id else "SYSTEM",
            actor_id=actor_id,
            action="MEDIA_REJECTED_PURGED",
            resource_type="media_objects",
            resource_id=media.id,
            reason=reason,
            request_id=request_id,
        )

    # 3. Past retention_until (READY or EXPIRED) -> delete storage objects, mark PURGED
    retention_rows = (
        await session.scalars(
            _scope(
                select(MediaObject).where(
                    MediaObject.lifecycle_state.in_(
                        [MediaLifecycleState.READY, MediaLifecycleState.EXPIRED]
                    ),
                    MediaObject.retention_until.is_not(None),
                    MediaObject.retention_until <= current,
                )
            )
        )
    ).all()
    for media in retention_rows:
        if storage.exists(media.staging_key):
            storage.delete_object(media.staging_key)
            deleted_storage_objects += 1
        if media.final_key and storage.exists(media.final_key):
            storage.delete_object(media.final_key)
            deleted_storage_objects += 1
        media.lifecycle_state = MediaLifecycleState.PURGED
        media.purged_at = current
        purged_retention_count += 1
        await write_audit_log(
            session,
            school_id=media.school_id,
            actor_type="TEACHER" if actor_id else "SYSTEM",
            actor_id=actor_id,
            action="MEDIA_RETENTION_PURGED",
            resource_type="media_objects",
            resource_id=media.id,
            reason=reason,
            request_id=request_id,
        )

    await session.commit()
    return {
        "expired_staging_count": expired_staging_count,
        "purged_rejected_count": purged_rejected_count,
        "purged_retention_count": purged_retention_count,
        "deleted_storage_objects": deleted_storage_objects,
    }


def register_handlers() -> None:
    """Register VERIFY_MEDIA result & fail handlers with job_service when present (M2+)."""
    try:
        from backend.app.services import job_service
    except ImportError:
        return

    reg_result = getattr(job_service, "register_job_result_handler", None)
    if callable(reg_result):
        reg_result(TaskKind.VERIFY_MEDIA, handle_verify_media_result)
    reg_fail = getattr(job_service, "register_job_fail_handler", None)
    if callable(reg_fail):
        reg_fail(TaskKind.VERIFY_MEDIA, handle_verify_media_fail)
