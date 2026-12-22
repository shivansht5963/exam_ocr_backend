# ML Lite — Exam Management Backend, Shared Validator & Kaggle Worker

A lightweight, **$0 free-tier** FastAPI + PostgreSQL/SQLite backend, pure-Decimal rubric validator, and Kaggle GPU (`Qwen3-VL-8B` + LoRA) / CPU pull-worker platform for teacher-led handwritten exam grading.

## Repository Layout

```text
ml_lite_backend/
├── backend/                # Lightweight FastAPI web service (zero torch/transformers/opencv)
│   ├── app/
│   │   ├── api/            # Versioned /v1 REST routers (auth, admin, roster, media, exams, submissions, marking, jobs, worker, qbank, profiles)
│   │   ├── core/           # Security (Argon2id/HS256/HMAC), concurrency (ETag/If-Match), feature flags, privacy-safe log redactor
│   │   ├── db/             # 39 normalized ORM models, Alembic migrations, advisory-locked startup seed
│   │   ├── schemas/        # Pydantic v2 request/response contracts
│   │   └── services/       # Storage (Local + S3 B2/R2), ReportLab print PDFs, lease queue, Groq bridge, grading, exports
│   ├── tests/              # Offline API/DB/T01-T08 + M6/M7 integration suite
│   ├── Dockerfile          # Slim Python 3.10 Render container
│   ├── requirements.txt
│   └── .env.example
├── shared/                 # Pure-Python contracts & anti-leak Decimal rubric validator
│   ├── schemas.py
│   ├── grading_validator.py
│   └── tests/
├── worker/                 # Headless pull worker (CPU verifier, PDF/template aligner, 186-box grid slicer, Qwen3-VL manager)
│   ├── kaggle/             # kernel-metadata.json & run_worker_kaggle.ipynb
│   ├── kaggle_sync.py      # Kaggle CLI dataset & metadata validator/sync tool
│   └── tests/
├── docs/
│   └── postman_collection.json
├── scripts/
│   └── e2e_curl_verify.ps1 # Reproducible live server + curl.exe E2E verification script
├── .github/workflows/ci.yml
└── render.yaml
```

## Key Guarantees

- **Strict Tenant & Class Isolation (`T01`):** Every school-owned table carries composite `(school_id, id)` foreign keys; `TEACHER` routes verify explicit `teacher_classes` assignments; session revocation and refresh-token reuse detection take effect immediately.
- **Two-Stage Upload Verification (`T02`, `T08`):** Clients upload to `staging/{media_id}` via 5-minute signed URLs. JPEG/PNG (`<= 10 MB`) are streamed and verified inline (`magic bytes + PIL + SHA-256 + deduplication`) and sealed to `final/`; PDFs (`<= 25 MB`) are queued to `VERIFY_MEDIA` workers.
- **Lease-Protected Pull Queue (`T03`):** `ai_jobs` uses `FOR UPDATE SKIP LOCKED` on PostgreSQL (and serialized atomic CAS on SQLite) with 120s leases, 30s worker heartbeats, exponential backoff (`15s`, `60s`, max 3 attempts), and `409 Conflict` rejection on stale leases or superseded revisions.
- **Printed Corner-Marked Templates + Out-of-Order Continuation (`T04`):** `reportlab` generates zero-PII A4 papers with 4 corner fiducials (`PV-...`) plus a continuation sheet, while ordinary-paper `Q3 before Q1` and multi-page continuations map cleanly via ordered `answer_spans`.
- **Snapshot Freeze & Optimistic Locking (`T05`):** Publishing freezes `exam_versions`, `exam_questions`, `choice_groups`, and `exam_roster`; edits to transcripts invalidate dependent AI drafts (`is_stale=True`); stale `If-Match` headers return `412 Precondition Failed`.
- **Anti-Leak & Exact Decimal Grading (`T06`):** `shared/grading_validator.py` enforces `Decimal` arithmetic (`0.5` step default), exact criterion coverage, verbatim substring evidence, and raises `ValueError` if evaluation keys (`ground_truth`, `human_awarded_marks`, `true_transcript`, `student_name`) or student PII enter any live Groq or worker grading payload.
- **Immutable Releases & Formula-Safe CSV (`T07`):** Reopening an approved script requires a non-empty reason and creates revision 2 without mutating release 1; `results.csv` neutralizes spreadsheet formula cells (`=`, `+`, `-`, `@`, `\t`, `\r`).
- **Feature-Flagged Extensions (`M6`, `M7`):**
  - `ENABLE_QUESTION_BANKS`: multi-file PDF/scan banks, Groq/worker analysis, question version editing, exam import, and AI draft answer keys.
  - `ENABLE_HANDWRITING_PROFILES`: 186-box `A-Z`/`a-z`/`0-9` calibration grid PDFs, deterministic OpenCV cell slicing, CER & digraph confusion mining, and consent-gated writer-grouped anonymized research exports.

## Local Quickstart

1. **Create environment file (never commit `.env`):**
   ```powershell
   Copy-Item .env.example .env
   ```
2. **Install backend + CPU worker dependencies:**
   ```powershell
   pip install -r backend/requirements.txt
   pip install httpx pydantic pypdf opencv-python-headless numpy Pillow pytest pytest-anyio
   ```
3. **Run the automated test suite:**
   ```powershell
   pytest shared/tests backend/tests worker/tests -v
   ```
4. **Start the local FastAPI server (auto-runs Alembic migrations + idempotent demo seed):**
   ```powershell
   uvicorn backend.app.main:app --host 127.0.0.1 --port 8000
   ```
   - Demo Admin: `admin@demo.school` / `AdminDemo!2026` (or `SEED_ADMIN_PASSWORD`)
   - Demo Teacher: `teacher@demo.school` / `TeacherDemo!2026` (or `SEED_TEACHER_PASSWORD`)
   - Swagger UI: `http://127.0.0.1:8000/docs`
5. **Run the reproducible live HTTP + `curl.exe` E2E verification:**
   ```powershell
   .\scripts\e2e_curl_verify.ps1 -BaseUrl http://127.0.0.1:8000
   ```
6. **Import Postman Collection:**
   Import `docs/postman_collection.json` into Postman and point `base_url` at `http://127.0.0.1:8000`.

## Kaggle CLI & GPU Worker Setup

Validate worker metadata and verify Kaggle dataset connectivity:
```powershell
python -m worker.kaggle_sync --validate --check-datasets
```

Attached Kaggle datasets configured in `worker/kaggle/kernel-metadata.json`:
- `shivanshtiwari907/exam-ocr-datalake`
- `shivanshtiwari907/exam-ocr-8b-model` (LoRA adapter; `ModelManager` uses scoped `disable_adapter()` in `try/finally` for printed scans and fallback text tasks)

To run the headless CPU worker locally against a running backend:
```powershell
python -m worker.worker_kaggle --backend-url http://127.0.0.1:8000 --worker-token dev-worker-token-local --once
```

## Production Deployment (Render + Neon + Backblaze B2 / Cloudflare R2)

`render.yaml` and `backend/Dockerfile` target Render Free Web Service (`<= 150 MB` RAM):
1. Provision a Neon Free PostgreSQL database and set `DATABASE_URL=postgresql+asyncpg://...`.
2. Provision a private Backblaze B2 or Cloudflare R2 bucket and set `STORAGE_BACKEND=s3`, `S3_BUCKET`, `S3_REGION`, `S3_ENDPOINT_URL`, `S3_ACCESS_KEY_ID`, `S3_SECRET_ACCESS_KEY`.
3. Optionally enable Groq text AI with `CLOUD_AI_ENABLED=true` and `GROQ_API_KEY`.
4. Deploy via `render.yaml`; startup automatically acquires a PostgreSQL advisory lock (`72839104`), runs `alembic upgrade head`, and seeds initial data idempotently.
