# Folio release plan

Keep real student records out of the pilot until the school approves the data flow and retention period. Use the existing Railway trial and Kaggle free quota. Stop before any paid operation.

## 1. Protect exam integrity

- Match each answer span to its own page. Missing or conflicting media must stop OCR for that answer. Exercise out-of-order pages, duplicates, an absent student and a missing page.
- Verify that a teacher cannot see another school's data. Reject stale OCR and duplicate jobs. Keep teacher approval mandatory before release.
- Check API database readiness separately from GPU and archive configuration. An unconfigured worker must give an actionable error. A failed launch must allow a retry.

## 2. Prove both processing paths

- Run the backend suite and the web workflow against disposable data. Test login, exam and key creation, publishing, capture, interrupted upload, review, approval and CSV export.
- Run the trained adapter on known synthetic pages. Compare the transcription and the suggested marks with a teacher key. This checks model behavior separately from production connectivity.
- In Railway, the owner sets KAGGLE_API_TOKEN on folio-api. In the private Kaggle worker attach BACKEND_URL (API origin) and matching WORKER_TOKEN via Kaggle Secrets. Enable KAGGLE_LAUNCH_ENABLED only when ready. Never put secrets in a notebook, issue or repo.
- Repeat the workflow on Railway with a dummy exam. Require a fresh worker heartbeat, successful claim, correct page mapping, OCR and validated grade. Verify encrypted archive upload and retrieval after clearing a test cache. Simulate worker interruption in staging. Ensure one result after retry.

## 3. Run a supervised field trial

Use two teachers, two Android devices including an older phone, Chrome PWA and 10 fictitious students. Prepare two questions each, one absent student and at least 20 pages including a continued answer, blank, crossed-out text, numerals, faint pencil, rotated page, glare and handwriting in the languages the school uses. Record a manual transcript and independent marks before seeing suggestions.

1. Install the signed APK and PWA. Sign in, deny then allow camera access, create and publish an exam. Capture over Wi-Fi and mobile data. Switch to airplane mode during an upload, restart the app, reconnect and retry. Check the queue against the roster.
2. Check every page, question, transcription and mark. Test corrections, rejected suggestions and a deliberate rubric mismatch. Record time to first result, total processing time, transcription errors, correction time and differences from manual marks.
3. Attempt premature release. Approve after review, record absence, publish, reopen on the other device and compare the exported CSV row by row. Repeat with another exam and a new session.

## 4. Release criteria

Require zero missing, duplicated or misassigned pages, zero unauthorized reads or premature releases and exact agreement of exported rows, totals and absences with approved results. Keep automated suggestions in review until teachers agree on acceptable accuracy and turnaround for each language. A failed integrity check stops the pilot. Preserve anonymized diagnostics, fix and repeat.

Before admitting real data, replace demo access with named accounts, protect signing and encryption keys, test restoring PostgreSQL and archived media in isolation, check quota headroom, and agree on deletion, incident response and who monitors failed jobs. Keep the last tested release pinned for rollback. If GPU fails, pause automatic processing and use supervised manual marking.

## First phone rehearsal

Use the demo school only. Start on the web in Chrome if the APK download is blocked. Use an ordinary paper, one 2-mark question and fictional roll 101. First make a manual release with rolls 102 and 103 absent. Repeat in a new exam through **Inbox → Start Processing** after configuring the worker. The two CSV files should agree on marks and attendance.

**Question** — What do plants use sunlight to make?

**Rubric** — Award 2 for glucose or an approved equivalent, otherwise 0. Handwrite “Q1. Plants use sunlight to make glucose.” on a clean page. Take a photo, then repeat with a shadow. For a negative control, use a new exam with “Q1. Plants make rocks.” Never change the key after reading the output. A blank page should be flagged for review.

| Check | Expected | Actual |
| --- | --- | --- |
| Login and roster | Teacher sees the assigned class | |
| Camera deny and retry | No lost draft, one saved page | |
| Upload interrupted | Recovery after reconnect, no duplicate submission | |
| Mapping | Roll 101, Q1, correct photo and crop | |
| Transcript | “glucose” preserved, no invented content | |
| Suggested mark | 2 for correct, 0 for negative control | |
| Approval | Only a teacher can release reviewed marks | |
| Export | Exactly 3 rows, 101 present, 102 and 103 absent with empty marks | |
| Restart | Approved result and scan still accessible | |

Record phone model, OS, build, anonymous exam code, network, time to first result and corrections. Exclude names, photos, passwords and signed URLs from bug reports. Stop the test immediately for any wrong-student page, missing submission or mismatch in released marks.

## Private GPU release checks (1.3)

1. Use one API process and set HF_LOOPBACK_PORT to its local listening port. Keep HF_TOKEN in the API service only. Restrict it to read the private Gradio Space in HF_SPACE_ID. Set OCR_PROVIDER=huggingface when ready. Explicit OCR_PROVIDER=kaggle returns to the previous school queue. Check /v1/health for configuration and use a synthetic exam to verify actual access. Never start a school queue as a connectivity check.
2. In an exam, Start Processing reserves its linked worker. Only mapping and handwriting jobs for that exam can use the temporary worker credential. The Space receives re-encoded image pixels, which may still contain handwriting and names. Confirm school permission. For scans containing personal details, redact those regions first. No provider can approve or publish marks.
3. The API checks ZeroGPU allowance and private hardware before each uncached call. Defaults are 90 seconds required and 12 calls per run. A pause leaves the page queued without spending an attempt. Restart after quota resets or explicitly select exam-scoped Kaggle if offered. Legacy and independently launched school workers have a wider scope. Keep them stopped during isolated tests.
4. For a replacement model deploy a private compatible /transcribe endpoint, set HF_SPACE_ID, OCR_BASE_MODEL and the new revision and adapter digest. Shared OCR_BASE_REVISION and OCR_ADAPTER_SHA256 override HF_BASE_REVISION and HF_ADAPTER_SHA256. Check both worker paths. A response with mismatched revision, digest prefix or missing GPU must pause.
5. Visual triage is advisory. Dense outlines and lines through handwriting may trigger manual review on the Space path. Verify the original before accepting marks. Keep uncertain text. Test blank paper, cancellations, diagrams and underlines separately. Never infer recognition accuracy from one synthetic page.
6. The opt-in FOLIO_HF_SYNTHETIC_PAGE tests require the exact pinned fictional sheet, an isolated test database and a local HF login. The browser test expects localhost ports 4161 (web) and 8161 (API). Disable archival and cloud grading for these tests. Rehearse encrypted database recovery before release. Validate cloud grading separately on synthetic inputs.
