"""Opt-in synthetic test of a local Folio service's demo school via its normal HTTP API.

Run python -m scripts.verify_processing RUN_ID alongside the API. Creates one
clearly labelled exam and immutable demo results. Never use real student data.
"""
import csv
import hashlib
import io
import os
from pathlib import Path
import re
import sys
import tempfile
import time
from decimal import Decimal
from uuid import uuid4

import httpx

from scripts.science_smoke import PAPER


def note(*values):
    print("FolioPilot", *values, flush=True)


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def check_kaggle():
    """Diagnose SDK authorization using its own introspection endpoint, never print identity or secrets."""
    from backend.app.config import get_settings
    if not get_settings().prepare_kaggle():
        note("credential", "check-format")
        return
    from kaggle import api
    from kagglesdk.security.types.oauth_service import IntrospectTokenRequest
    raw = os.environ["KAGGLE_API_TOKEN"]
    with api.build_kaggle_client() as connection:
        request = IntrospectTokenRequest()
        request.token = raw.strip()
        try:
            status = connection.security.oauth_client.introspect_token(request)
        except Exception as error:
            note("credential", "http", getattr(getattr(error, "response", None), "status_code", None))
            return
        if not status.active:
            note("credential", "inactive")
        elif status.username != "shivanshtiwari907":
            note("credential", "owner-mismatch")
        else:
            note("credential", "active")


def fixture():
    from kaggle import api
    with tempfile.TemporaryDirectory() as folder:
        api.dataset_download_file("shivanshtiwari907/folio-science-handwriting-fixture", "answer.jpg",
                                  path=folder, quiet=True, unzip=True)
        return (Path(folder) / "answer.jpg").read_bytes()


class Pilot:
    def __init__(self, run_id):
        require(re.fullmatch(r"[a-z0-9-]{5,40}", run_id), "run-id")
        self.title = "Synthetic OCR test " + run_id
        self.client = httpx.Client(base_url="http://127.0.0.1:" + str(int(os.environ["PORT"])),
                                   trust_env=False, timeout=90)
        self.session = {}
        self.stage = "startup"

    def call(self, path, data=None, method=None, etag=None):
        headers = {"Idempotency-Key": str(uuid4())}
        if self.session:
            headers["Authorization"] = "Bearer " + self.session["access_token"]
        if etag is not None:
            headers["If-Match"] = f'"{etag}"'
        res = self.client.request(method or ("GET" if data is None else "POST"),
                                  "/v1" + path, json=data, headers=headers)
        if res.status_code == 401 and self.session and path != "/auth/refresh":
            self.session = self.call("/auth/refresh", {"refresh_token": self.session["refresh_token"]})
            headers["Authorization"] = "Bearer " + self.session["access_token"]
            res = self.client.request(method or ("GET" if data is None else "POST"),
                                      "/v1" + path, json=data, headers=headers)
        if not res.is_success:
            code = res.json().get("error_code", "") if "json" in res.headers.get("content-type", "") else ""
            note("http", res.status_code, code if re.fullmatch("[A-Z_]{1,50}", code) else "ERROR")
            raise RuntimeError("api")
        if path.endswith(".csv"):
            return res.content.decode("utf-8-sig")
        return res.json() if res.content else None

    def create(self, assignment):
        self.stage = "create"
        exam = self.call("/exams", dict(title=self.title, total_marks="4.0", capture_mode="ORDINARY_PAPER",
                         class_id=assignment["class_id"], subject_id=assignment["subject_id"]))
        base = "/exams/" + exam["id"]
        for i, (prompt, key, rubric, _) in enumerate(PAPER, 1):
            q = self.call(base + "/questions", dict(label=f"Q{i}", prompt_text=prompt,
                          max_marks="2.0", mark_step="0.5", is_required=True))
            a = self.call("/questions/" + q["source_question_id"] + "/answer-key",
                          dict(source="TEACHER_TYPED", reference_text=key,
                               criteria=[dict(id="C1", description=rubric, max_marks="2.0")]), "PUT")
            self.call("/answer-keys/" + a["id"] + "/approve", {})
        self.call(base + "/publish", {})
        note("published-demo")
        return base

    def submit(self, base, row, page):
        self.stage = "upload"
        m = self.call("/uploads/presign", dict(purpose="SUBMISSION_PAGE", mime_type="image/jpeg",
                                               size_bytes=len(page)))
        url = m["upload_url"].removeprefix("https://folio-api-production-7aed2c0c.up.railway.app")
        require(url.startswith("/v1/storage/local/"), "storage")
        response = self.client.put(url, content=page, headers={"Content-Type": "image/jpeg"})
        require(response.is_success, "upload")
        ready = self.call("/uploads/" + m["media_id"] + "/confirm", {})
        require(ready["lifecycle_state"] == "READY", "media")
        self.stage = "submit"
        sub = "/submissions/" + self.call(base + "/submissions", {"exam_roster_id": row["id"]})["id"]
        self.call(sub + "/pages", {"media_ids": [m["media_id"]]}, "PUT")
        self.call(sub + "/process", {})
        return sub

    def wait(self, paths, limit):
        self.stage = "processing"
        last = None
        start = time.monotonic()
        while time.monotonic() - start < limit:
            items = [self.call(s) for s in paths]
            if all(s["state"] == "NEEDS_REVIEW" for s in items):
                note("read", len(paths), "seconds", int(time.monotonic() - start))
                return
            if any(s["state"] == "NEEDS_INPUT" for s in items):
                note("teacher-input-required")
                raise ValueError("mapping")
            state = self.call("/ai/status")
            current = state["launch_state"], state["queue_depth"]
            if last != current:
                note("queue", *current)
                last = current
            if current[0] == "failed" or current[1] == 0:
                # Results can land between reading the submission and checking the queue.
                if all(self.call(s)["state"] == "NEEDS_REVIEW" for s in paths):
                    return
                raise ValueError("stalled")
            time.sleep(5 if current[0] != "queued" else 20)
        raise TimeoutError("gpu")

    def review(self, path):
        self.stage = "review"
        detail = self.call(path)
        answers = sorted(detail["answers"], key=lambda a: a["question_label"])
        require([a["question_label"] for a in answers] == ["Q1", "Q2"], "labels")
        for i, ans in enumerate(answers):
            revision = ans["revisions"][-1]
            require(revision["linked_ocr_run_id"] and not revision["editor_teacher_id"], "origin")
            text = revision["transcript_text"]
            require(text.split() == PAPER[i][3].split(), "transcript")
            self.stage = "grade"
            url = "/answers/" + ans["id"]
            grade = self.call(url + "/grade", {})
            draft = grade.get("draft") or {}
            score = 2 - i
            note("grade", i+1, grade["mode"], draft.get("validation_status"), draft.get("raw_total"))
            require(grade["mode"] == "inline_groq" and draft["validation_status"] == "VALID"
                    and Decimal(draft["raw_total"]) == score, "grade")
            self.stage = "decision"
            current = next(a for a in self.call(path)["answers"] if a["id"] == ans["id"])
            require(not current["current_decision_id"] and current["revisions"][-1]["id"] == revision["id"],
                    "changed")
            self.call(url + "/decision", dict(criterion_marks=[dict(id="C1", marks=str(score), evidence=text)]),
                      "PUT", current["etag"])
        self.stage = "approve"
        self.call(path + "/approve", {}, etag=self.call(path)["etag"])

    def run(self):
        for _ in range(90):
            try:
                if self.call("/health")["schema_ready"]:
                    break
            except httpx.TransportError:
                pass
            time.sleep(2)
        self.stage = "login"
        self.session = self.call("/auth/login", dict(email="teacher@demo.school", school_slug="demo-school",
                                                     password=os.environ["SEED_TEACHER_PASSWORD"]))
        self.stage = "assignment"
        me = self.call("/me")
        matches = [c for c in me["classes"] if c["class_name"] == "Class 10-A"
                   and c["subject_name"] == "Computer Science" and c["term"] == "2026-T1"]
        status = self.call("/ai/status")
        note("preflight", "demo-classes", len(matches), "queued", status["queue_depth"],
             "online", status["workers_online"], "grading", status["cloud_ai_enabled"])
        if "--check" in sys.argv:
            self.stage = "credential"
            check_kaggle()
            return
        assignment, = matches
        self.stage = "queue"
        expected = status["queue_depth"]
        require(not status["workers_online"]
                and status["cloud_ai_enabled"], "busy")
        for _ in range(20):
            if self.call("/health")["flags"]["kaggle_launch_configured"]:
                break
            time.sleep(2)
        status = self.call("/ai/status")
        require(status["queue_depth"] == expected and status["launch_state"] == ("ready" if expected else "idle")
                and self.call("/health")["flags"]["kaggle_launch_configured"],
                "unconfigured")
        self.stage = "duplicates"
        listing = self.call("/exams?limit=200")
        require(not listing.get("next_cursor") and not any(e["title"] == self.title for e in listing["items"]),
                "existing")
        self.stage = "fixture"
        page = fixture()
        require(hashlib.sha256(page).hexdigest() ==
                "8de94e947965b51673711b7c7844c395ec5548488b2bddc743c81685b92f463c", "image")
        base = self.create(assignment)
        self.stage = "roster"
        rows = self.call(base + "/roster")
        require([(s["roll_number"], s["school_record_id"], s["display_name"]) for s in rows] ==
                [(n, "DEMO-" + n, "Student " + n) for n in ("101", "102", "103")], "roster")
        first = self.submit(base, rows[0], page)
        self.stage = "launch"
        spec = self.client.get("/openapi.json").json()["paths"]["/v1/ai/start"]["post"]
        require(any(p["name"] == "exam_id" for p in spec["parameters"]), "scope")
        self.call("/ai/start?exam_id=" + base.split("/")[-1], {})
        note("launch-accepted")
        self.wait([first], 14400)
        others = [self.submit(base, r, page) for r in rows[1:]]
        self.wait(others, 420)
        for sub in [first, *others]:
            self.review(sub)
        self.stage = "export"
        self.call(base + "/results/publish", {})
        exported = list(csv.DictReader(io.StringIO(self.call(base + "/results.csv"))))
        require(len(exported) == 3 and all(Decimal(r["total_marks"]) == 3 and
                Decimal(r["Q1"]) == 2 and Decimal(r["Q2"]) == 1 for r in exported), "csv")
        remaining = self.call("/ai/status")["queue_depth"]
        note("queue-before-after", expected, remaining)
        note("PASS", "students=3", "answers=6", "csv=3", "score=3/4")


if __name__ == "__main__":
    pilot = Pilot(sys.argv[1])
    try:
        pilot.run()
    except (Exception, SystemExit) as exc:
        note("STOP", pilot.stage, type(exc).__name__)
        sys.exit(1)
    finally:
        if pilot.session:
            try:
                pilot.call("/auth/logout", {"refresh_token": pilot.session["refresh_token"]})
            except Exception:
                pass
        pilot.client.close()
