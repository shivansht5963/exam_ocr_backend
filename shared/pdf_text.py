"""Shared PDF verification and labelled text extraction without GPU dependencies."""
from __future__ import annotations

import hashlib
import json
import re
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Union

from shared.schemas import PdfPageTextItem

DEFAULT_MAX_PDF_BYTES = 25 * 1024 * 1024
DEFAULT_MAX_PDF_PAGES = 30
DEFAULT_PDF_TIMEOUT_SECONDS = 30
DEFAULT_LOW_TEXT_CHAR_THRESHOLD = 20


class PdfVerificationError(ValueError):
    """Raised when a PDF fails isolated verification (oversized, corrupt, >30 pages, timeout)."""

    def __init__(self, error_code: str, message: str) -> None:
        super().__init__(message)
        self.error_code = error_code
        self.message = message


@dataclass
class PdfVerificationResult:
    size_bytes: int
    sha256: str
    page_count: int
    pages: list[PdfPageTextItem]
    extracted_questions: list[dict[str, Any]] = field(default_factory=list)


_SUBPROCESS_PYPDF_SCRIPT = r"""
import json
import sys
if sys.platform == "linux":
    import resource
    resource.setrlimit(resource.RLIMIT_AS, (256 * 1024**2, 256 * 1024**2))
from pypdf import PdfReader

pdf_path = sys.argv[1]
max_pages = int(sys.argv[2])
low_text_threshold = int(sys.argv[3])

try:
    reader = PdfReader(pdf_path, strict=False)
except Exception as exc:
    print(json.dumps({"ok": False, "error_code": "CORRUPT_PDF", "message": f"Failed to open PDF: {exc}"}))
    sys.exit(2)

if getattr(reader, "is_encrypted", False):
    try:
        dec = reader.decrypt("")
        if dec == 0:
            print(json.dumps({"ok": False, "error_code": "ENCRYPTED_PDF", "message": "Encrypted PDF is not supported."}))
            sys.exit(2)
    except Exception as exc:
        print(json.dumps({"ok": False, "error_code": "CORRUPT_PDF", "message": f"Failed to decrypt PDF: {exc}"}))
        sys.exit(2)

try:
    page_count = len(reader.pages)
except Exception as exc:
    print(json.dumps({"ok": False, "error_code": "CORRUPT_PDF", "message": f"Corrupt PDF page tree: {exc}"}))
    sys.exit(2)

if page_count <= 0:
    print(json.dumps({"ok": False, "error_code": "CORRUPT_PDF", "message": "PDF contains zero pages."}))
    sys.exit(2)

if page_count > max_pages:
    print(json.dumps({"ok": False, "error_code": "PDF_PAGE_LIMIT_EXCEEDED", "message": f"PDF has {page_count} pages (max {max_pages})."}))
    sys.exit(2)

pages = []
for idx, page in enumerate(reader.pages, start=1):
    try:
        txt = page.extract_text() or ""
    except Exception:
        txt = ""
    stripped = txt.strip()
    char_count = len(stripped)
    if char_count > 50000:
        print(json.dumps({"ok": False, "error_code": "PDF_TEXT_LIMIT", "message": "Page text exceeds limit."}))
        sys.exit(2)
    pages.append({
        "page_num": idx,
        "text": stripped,
        "char_count": char_count,
        "needs_ocr_fallback": char_count < low_text_threshold,
    })

print(json.dumps({"ok": True, "page_count": page_count, "pages": pages}))
"""


def _extract_questions_from_pages(pages: list[PdfPageTextItem]) -> list[dict[str, Any]]:
    """Heuristic extraction of labelled questions from extracted digital PDF text."""
    label = re.compile(
        r"^(?:Q(?:uestion)?\s*\.?\s*(\d+(?:\([a-z0-9]+\)|[a-z])?)\s*[.):\-]?"
        r"|(\d+(?:\([a-z0-9]+\))?)[.):](?=\s|$))(?=\s|$)\s*(.*)$",
        re.I,
    )
    marks = re.compile(r"^(\d+(?:\.\d{1,2})?)\s*marks?\s*(?=Q|$)", re.I)
    questions: list[dict[str, Any]] = []
    current = None
    for page in pages:
        folio = bool(re.match(r"FOLIO\s*/", page.text, re.I))
        if folio:
            current = None
            if "CONTINUATION SHEET" in page.text[:80]:
                continue
        pending_marks = None
        for line in page.text.splitlines():
            text = line.strip()
            if not text:
                continue
            if folio:
                prefix = marks.match(text)
                if prefix:
                    pending_marks = prefix.group(1)
                    text = text[prefix.end():]
                    if not text:
                        continue
            match = label.match(text)
            if match:
                number = match.group(1) or match.group(2)
                current = {"label": "Q" + number, "page_num": page.page_num,
                           "prompt_text": match.group(3).strip()}
                if pending_marks:
                    current["max_marks"] = pending_marks
                    pending_marks = None
                questions.append(current)
            elif current is not None:
                current["prompt_text"] = (current["prompt_text"] + " " + text).strip()
    return questions


def verify_and_extract_pdf_subprocess(
    pdf_path: Union[str, Path],
    *,
    max_bytes: int = DEFAULT_MAX_PDF_BYTES,
    max_pages: int = DEFAULT_MAX_PDF_PAGES,
    timeout_seconds: int = DEFAULT_PDF_TIMEOUT_SECONDS,
    low_text_char_threshold: int = DEFAULT_LOW_TEXT_CHAR_THRESHOLD,
) -> PdfVerificationResult:
    """Verify PDF bounds & integrity via pypdf in an isolated subprocess and extract text."""
    path = Path(pdf_path)
    if not path.is_file():
        raise PdfVerificationError("FILE_NOT_FOUND", f"PDF file not found: {path}")

    size_bytes = path.stat().st_size
    if size_bytes <= 0:
        raise PdfVerificationError("EMPTY_FILE", "PDF file is empty.")
    if size_bytes > max_bytes:
        raise PdfVerificationError(
            "FILE_TOO_LARGE",
            f"PDF size {size_bytes} bytes exceeds max {max_bytes} bytes.",
        )

    sha256_hash = hashlib.sha256()
    with path.open("rb") as fh:
        head = fh.read(1024)
        if b"%PDF-" not in head:
            raise PdfVerificationError("INVALID_PDF_HEADER", "Missing %PDF- magic header.")
        sha256_hash.update(head)
        while chunk := fh.read(65536):
            sha256_hash.update(chunk)
    digest = sha256_hash.hexdigest()

    try:
        proc = subprocess.run(
            [
                sys.executable,
                "-I",
                "-c",
                _SUBPROCESS_PYPDF_SCRIPT,
                str(path),
                str(max_pages),
                str(low_text_char_threshold),
            ],
            env={"PYTHONUTF8": "1"},
            capture_output=True,
            text=True,
            timeout=timeout_seconds,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        raise PdfVerificationError(
            "PDF_TIMEOUT",
            f"PDF verification timed out after {timeout_seconds}s.",
        ) from exc

    stdout = (proc.stdout or "").strip()
    if not stdout:
        stderr = (proc.stderr or "").strip()
        raise PdfVerificationError(
            "CORRUPT_PDF",
            f"PDF subprocess returned empty output (rc={proc.returncode}): {stderr}",
        )

    try:
        data = json.loads(stdout.splitlines()[-1])
    except json.JSONDecodeError as exc:
        raise PdfVerificationError("CORRUPT_PDF", f"Invalid PDF probe JSON: {stdout}") from exc

    if not data.get("ok"):
        raise PdfVerificationError(
            str(data.get("error_code", "CORRUPT_PDF")),
            str(data.get("message", "PDF verification failed.")),
        )

    pages = [PdfPageTextItem.model_validate(item) for item in data["pages"]]
    extracted_questions = _extract_questions_from_pages(pages)
    return PdfVerificationResult(
        size_bytes=size_bytes,
        sha256=digest,
        page_count=int(data["page_count"]),
        pages=pages,
        extracted_questions=extracted_questions,
    )
