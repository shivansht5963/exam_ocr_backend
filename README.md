# ML Lite — Exam Management Backend, Shared Validator & Kaggle Worker

## Railway production

The [Folio web app](https://folio-web-production-74e63682.up.railway.app) proxies
`/v1` to the [Railway API](https://folio-api-production-7aed2c0c.up.railway.app/v1/health).
Use the repository root and `railway.json` for GitHub-based deployments. The initial
deployment uses the official Python image and a checksum-verified GitHub tarball.
It stays pinned until its startup command is updated or the Railway GitHub integration
is connected and the custom start command is cleared.

- Use Railway Postgres via `DATABASE_URL=${{Postgres.DATABASE_URL}}`, port 8000,
  `ENVIRONMENT=production`, and `STORAGE_BACKEND=kaggle`.
- Set separate random values for `JWT_SECRET`, `STORAGE_SIGNING_SECRET` and
  `WORKER_TOKEN` (at least 32 characters each) plus unique initial passwords
  `SEED_ADMIN_PASSWORD` and `SEED_TEACHER_PASSWORD`. The seed logins are
  `admin@demo.school` and `teacher@demo.school`. Changing seed values after
  initialization does not change existing passwords or worker registrations.
- Give only the API service a private Kaggle token in `KAGGLE_API_TOKEN`.
  Use Settings → API → Generate New Token on the notebook owner’s account.
  Copy the complete token starting with `KGAT_` to the production API service,
  then deploy. A legacy JSON key or a browser authorization code cannot be used.
  For automatic launches set `KAGGLE_SESSION_ORIGIN` to the API HTTPS origin
  without a path and `KAGGLE_LAUNCH_ENABLED=true`. Keep the worker private and
  restrict edit access to its owner. Each approved launch generates a fresh
  bearer inside Kaggle. The API verifies its fingerprint in the authenticated
  live output of the exact version it created, with a new launch ID. The bearer
  is sent only to that API over HTTPS. It expires at the run limit and is
  retired when Kaggle reports a terminal state. The worker checks /v1/worker/ready
  before downloading code or claiming school work. Missing proof fails closed.
  Manual runs without a launch ID still require notebook secrets BACKEND_URL
  and WORKER_TOKEN. Keep every credential out of Git.
- Check `/v1/health` for database connectivity. A failed database query returns
  503. In production, `flags.kaggle_launch_configured` and
  `flags.kaggle_archive_configured` stay false until the API verifies both the
  worker registration and access to its private notebook. A missing or malformed
  token requires a corrected value and a new deployment. Network or authorization
  failures retry after three minutes. PostgreSQL retains pending uploads.
  These startup checks do not exercise the GPU or prove archive writes. Verify
  a fresh worker heartbeat and archive read before the [pilot](PRODUCTION_PLAN.md).
- Submit scans, then choose **Inbox → Start Processing**. One authenticated
  request launches the school's queue. To isolate a test, the API also accepts
  `POST /v1/ai/start?exam_id=<uuid>` with a verified session. It checks teacher
  access and limits job claims and lease recovery to that exam's submissions
  and answers. A later unscoped run returns to the normal school queue.
  Check worker heartbeat and pending count.
  The worker requests a T4, exits after three idle minutes, and has a two-hour
  session cap. Manual grading remains available.
- For a manual batch, open the private [Folio Manual OCR notebook](https://www.kaggle.com/code/shivanshtiwari907/folio-manual-ocr)
  and enable its existing `WORKER_TOKEN` secret under Add-ons → Secrets. The
  generated notebook already knows the Railway HTTPS address. With internet
  and the T4 accelerator enabled, choose **Run All** and wait for the
  **Folio worker online** message. The model and adapter are loaded first.
  The worker then claims the school's queued jobs, including earlier uploads.
  When it is online, new submissions use the same worker. It stops after
  fifteen idle minutes in this notebook. Stop the Kaggle session sooner
  when finished to preserve quota.
- Staged uploads and independent encryption keys live in PostgreSQL. The API
  batches sealed uploads older than three minutes into separate private Kaggle
  datasets. It keeps the PostgreSQL buffer until Kaggle lists the archived file.
  Retain database backups including the keys. Deletion drops the per-file key,
  leaving opaque ciphertext in the immutable dataset. Monitor database capacity
  and archive errors if Kaggle is unavailable. Training data is kept separate.
- Check `/v1/health` for schema readiness. This does not test Kaggle credentials
  or GPU availability. Avoid proxy access logs containing signed URLs.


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
│   │   └── services/       # Storage (Kaggle, local, S3), ReportLab print PDFs, lease queue, Groq bridge, grading, exports
│   ├── tests/              # Offline API/DB/T01-T08 + M6/M7 integration suite
│   ├── Dockerfile          # Python 3.12 Railway container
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
   pip install httpx pydantic pypdf opencv-python-headless numpy Pillow pytest anyio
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

Only inference weights are attached to each worker. The training lake stays separate.
- `shivanshtiwari907/exam-ocr-8b-model` (LoRA adapter; `ModelManager` uses scoped `disable_adapter()` in `try/finally` for printed scans and fallback text tasks)

To run the headless CPU worker locally against a running backend:
```powershell
python -m worker.worker_kaggle --backend-url http://127.0.0.1:8000 --worker-token dev-worker-token-local --once
```

## Folio 1.1 processing setup

**Manual path.** In Question banks, choose Type or paste, enter one question per line and review marks before saving. Use Import from bank on a draft of the same subject. Search, select questions or select the entire set. Approve each answer key before publishing. Existing published exams keep their original print layout and scan coordinates.

**Printing.** Use A4 at actual size and keep all four corner squares visible. The v2 form uses 8 mm ruling, an anonymous candidate code and an extra continuation sheet. For automatic alignment select Template first. Upload pages in their printed order. Confirm the candidate and review all suggested marks before release. The 6-bit scanner supports up to 63 pages per paper including the continuation.

**Optional text AI.** Choose one provider on the API service. Groq uses `CLOUD_AI_PROVIDER=groq`, `GROQ_API_KEY` and `GROQ_MODEL`. For xAI Grok use `CLOUD_AI_PROVIDER=xai`, `XAI_API_KEY` and the exact `XAI_MODEL` enabled on that account. Set secrets in the service dashboard. Enable `CLOUD_AI_ENABLED` only after checking privacy, cost and quota. No cross-provider credential fallback occurs. The health flag means the selected configuration is complete. Verify it with a non-sensitive test question. Text AI does not start the image-processing worker.

**Regression check.** From the repository root, set `FOLIO_SAMPLE_DIR` to an existing empty output directory and run `python -m pytest -q backend/tests/test_m3_exams_snapshots_and_print.py -k printed_bank` with both feature flags on. This builds fictional student and teacher PDFs through the API and checks straight and tilted pages through the worker. Keep the confidential teacher PDF separate when distributing papers.

### Digital question banks

With LOCAL_BANK_PDF=true and question banks enabled, the API verifies text PDFs in a bounded subprocess. Use numbered questions such as Q1 and Q2. Digital-only banks can be reviewed without a GPU. Check question boundaries and marks before saving. To use image-only scans, attach individual images and connect the OCR worker. Groq stays optional and requires private server configuration and explicit cloud analysis.

For an isolated model rehearsal set FOLIO_GPU_TEST=1 only on a prepared GPU host with Unsloth loaded first and the approved adapter mounted. Run backend/tests/test_print_to_release.py against its disposable fixtures. The expected answers include one deliberate mistake, with 2/4 released after review. The CPU version uses Tesseract on printed text.


## Changing OCR models

Set the OCR variables from .env.example on the API service. Each Start processing request that launches a new worker renders a private notebook with the approved model settings and pins the backend commit. A running worker retains its previous model until it exits.

1. Save the previous values, wait for an idle queue and upload a new LoRA to a separate private Kaggle dataset. Use an immutable dataset per release for simple rollback.
2. Set OCR_ADAPTER_DATASET to owner/slug and OCR_ADAPTER_SHA256 to the full SHA-256 of adapter_model.safetensors. Set OCR_ADAPTER_SUBDIR if multiple folders contain adapters. The folder needs adapter_config.json and adapter_model.safetensors. The base recorded by PEFT must match OCR_BASE_MODEL.
3. For a base change, update OCR_BASE_MODEL, OCR_BASE_REVISION (Hugging Face commit) and the compatible adapter together. OCR_ADAPTER_DATASET=off with the checksum and subdirectory cleared selects base-only OCR. Use compatible Unsloth vision models with the same chat and image interface. New architectures can require a different loader.
4. OCR_ML_COMMIT pins the preprocessing repository. OCR_LOAD_4BIT, OCR_MAX_PIXELS and OCR_MAX_NEW_TOKENS control inference. OCR_IDLE_SECONDS and OCR_RUN_SECONDS bound the session. Set GROQ_MODEL separately for cloud grading.
5. Deploy, start a new worker and check one known paper, including an incorrect answer. Inspect the stored model and adapter revisions, review the marks and compare the CSV. Restore the prior values and launch a fresh worker to roll back. Existing grades are preserved.

### Preparing a private Kaggle runtime

Run `scripts/prepare_ocr_runtime.py BASE_MODEL BASE_REVISION /kaggle/working/folio-cache`
from a private Kaggle CPU notebook, using a full Hugging Face commit. Save a completed
version with outputs. Set `OCR_RUNTIME_KERNEL` to its owner/slug and `OCR_RUNTIME_SHA256`
to the runtime.tar digest printed by that build. Set both on Railway in the same edit.
Never attach the worker secrets to the preparation notebook. Restrict write access
to the notebook since its dependencies execute with worker privileges.

Each GPU session verifies the package archive before extraction and checks Python,
model revision and model file sizes. The cached path uses offline Transformers and
PEFT. It does no pip install or network model fetch. Kaggle still has to schedule
a session, mount the output, fetch the two pinned source repositories and load
the model into GPU memory. Keep the same runtime for a compatible new adapter.
Rebuild for a new base, Python version or package set. Clear both cache variables
to use the online Unsloth path. A mismatched runtime fails closed.

One Start Processing request covers the queued school work. While waiting,
GET /v1/ai/status reports requested, queued or connecting. A worker claim or
heartbeat confirms the connection. The worker loads the model on first use,
polls within five seconds while warm and makes a final claim before exiting.
Exact single-page ordinary-paper segments can be reused once within five minutes
in that process. Changed or unclear mappings require a fresh crop read. Inspect
the transcript before grading. Teachers still control approval and release.

### Three-submission integration test

The optional command `python -m scripts.verify_processing RUN_ID` runs **once**
inside the API environment after startup. Supply a unique lowercase run ID of
5–40 letters, digits and hyphens. The tool calls the normal HTTP endpoints on
loopback using PORT and the demo teacher login configured on that server.
Only use it for the seeded demo school with an empty queue, approved free GPU
quota, an approved Groq configuration and the private synthetic handwriting
fixture. It creates a labelled exam in Class 10-A and publishes test results
for the three demo identities. Do not run it against real classes.

The test makes one launch request, submits two more copies of the same synthetic
page to the warm worker, checks all six transcripts and Groq scores, then
verifies approval and CSV totals. This tests routing and reuse with identical
input. Accuracy on different handwriting requires additional samples. A failed
check leaves the labelled test exam available for inspection. Logs use the
FolioPilot prefix and omit credentials, paper contents and student names.
