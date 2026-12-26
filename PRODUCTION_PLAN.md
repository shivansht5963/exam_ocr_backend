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
