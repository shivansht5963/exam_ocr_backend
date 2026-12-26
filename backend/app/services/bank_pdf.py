"""Bounded, non-GPU processing for digital question-bank PDFs."""
from __future__ import annotations

import asyncio
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory

from sqlalchemy import select

from backend.app.core.errors import AppError
from backend.app.db.models import MediaObject
from backend.app.services.audit_service import write_audit_log
from shared.pdf_text import (
    DEFAULT_MAX_PDF_BYTES, PdfVerificationError, verify_and_extract_pdf_subprocess,
)
from shared.schemas import MediaLifecycleState, MediaPurpose

# Only one parser subprocess and upload buffer per API process at a time.
_slots = asyncio.Semaphore(1)


def _read(storage, key):
    with TemporaryDirectory(prefix="folio-pdf-") as directory:
        path = Path(directory) / "paper.pdf"
        with path.open("wb") as out:
            for part in storage.iter_chunks(key):
                if out.tell() + len(part) > DEFAULT_MAX_PDF_BYTES:
                    raise PdfVerificationError("FILE_TOO_LARGE", "File exceeds PDF size limit.")
                out.write(part)
        result = verify_and_extract_pdf_subprocess(path, timeout_seconds=12)
        return result, path.read_bytes()


async def seal_bank_pdf(session, storage, media, actor_id, request_id):
    """Seal exactly the verified bytes, even if the staging upload changes."""
    async with _slots:
        if not await asyncio.to_thread(storage.exists, media.staging_key):
            raise AppError(422, "STAGING_OBJECT_MISSING", "Upload the PDF again.")
        try:
            result, body = await asyncio.to_thread(_read, storage, media.staging_key)
            if result.size_bytes != media.claimed_size_bytes:
                raise PdfVerificationError("SIZE_MISMATCH", "The upload size changed.")
        except PdfVerificationError as error:
            media.lifecycle_state = MediaLifecycleState.REJECTED
            media.rejection_code = error.error_code
            await session.commit()
            await asyncio.to_thread(storage.delete_object, media.staging_key)
            raise AppError(413 if error.error_code == "FILE_TOO_LARGE" else 422,
                           error.error_code, "Check that the PDF is readable, unlocked and at most 30 pages.") from None

        dest = f"final/{media.school_id}/{media.purpose.value}/{media.id}.pdf"
        await asyncio.to_thread(storage.put_bytes, dest, body, "application/pdf")
        media.final_key = dest
        media.verified_size_bytes = result.size_bytes
        media.verified_sha256 = result.sha256
        media.page_count = result.page_count
        media.lifecycle_state = MediaLifecycleState.READY
        media.verified_at = datetime.now(timezone.utc)
        await write_audit_log(session, school_id=media.school_id, actor_type="TEACHER",
                              actor_id=actor_id, action="BANK_PDF_VERIFIED",
                              resource_type="media_objects", resource_id=media.id,
                              request_id=request_id, metadata={"page_count": result.page_count})
        await session.commit()
        await asyncio.to_thread(storage.delete_object, media.staging_key)


async def extract_bank_file(db, storage, bank, file):
    media = await db.scalar(select(MediaObject).where(
        MediaObject.school_id == bank.school_id, MediaObject.id == file.media_id,
        MediaObject.purpose == MediaPurpose.QUESTION_BANK_FILE,
        MediaObject.lifecycle_state == MediaLifecycleState.READY,
        MediaObject.mime_type == "application/pdf",
    ))
    if not media or not media.final_key:
        raise AppError(409, "BANK_FILE_UNAVAILABLE", "A PDF is unavailable. Check your uploads.")
    try:
        async with _slots:
            parsed, _ = await asyncio.to_thread(_read, storage, media.final_key)
    except PdfVerificationError:
        raise AppError(422, "INVALID_BANK_PDF", "Unable to read this PDF.") from None
    if parsed.sha256 != media.verified_sha256:
        raise AppError(409, "BANK_FILE_CHANGED", "The saved document has changed. Upload it again.")
    if any(not page.text.strip() for page in parsed.pages):
        raise AppError(422, "SCANNED_PDF", "This PDF has image-only or blank pages. Remove blank pages and attach scans as images for OCR.")
    file.page_count = parsed.page_count
    file.extraction_status = "EXTRACTED"
    return {
        "bank_file_id": str(file.id), "file_order": file.file_order,
        "source_type": "DIGITAL_PDF", "page_count": parsed.page_count,
        "text": "\n".join(page.text for page in parsed.pages),
        "extracted_questions": parsed.extracted_questions, "warnings": [],
    }
