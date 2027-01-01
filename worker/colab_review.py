"""Interactive Folio review for one selected submission. No worker or queue access."""
from io import BytesIO
from urllib.parse import urljoin, urlsplit
from uuid import UUID

import httpx
from PIL import Image, ImageOps

ORIGIN = "https://folio-api-production-7aed2c0c.up.railway.app"


class Review:
    def __init__(self, transport=None):
        self._client = httpx.Client(transport=transport, timeout=60, follow_redirects=False)
        self._token = ""
        self._refresh = ""
        self._rows = []
        self._selected = None

    def _api(self, method, path, **kwargs):
        headers = {"Authorization": "Bearer " + self._token} if self._token else {}
        try:
            r = self._client.request(method, ORIGIN + "/v1" + path, headers=headers, **kwargs)
        except httpx.HTTPError:
            raise RuntimeError("Network error. Reload the script before retrying any save.") from None
        if not r.is_success:
            raise RuntimeError(f"Folio returned HTTP {r.status_code}. Sign in again for 401 or reload for 412.")
        return r.json() if r.content else None

    def login(self, email, password, school=""):
        if self._token:
            raise RuntimeError("Close this session before changing accounts.")
        data = self._api("POST", "/auth/login", json={
            "email": email.strip(), "password": password, "school_slug": school.strip() or None})
        self._token = data["access_token"]
        self._refresh = data["refresh_token"]

    def close(self):
        try:
            if self._refresh:
                self._api("POST", "/auth/logout", json={"refresh_token": self._refresh})
        finally:
            self._client.close()
            self._token = self._refresh = ""
            self._selected = None
            self._rows = []

    def inbox(self):
        self._selected = None
        self._rows = self._api("GET", "/inbox", params={"limit": 200})["items"]
        for i, row in enumerate(self._rows, 1):
            print(i, row["exam_title"], "• roll", row["roll_number"], "•", row["state"],
                  "• pages", row["page_count"])
        print("Showing up to 200 most recent submissions. Select one by its row number.")

    def select(self, number):
        self._selected = None
        if not 1 <= number <= len(self._rows):
            raise ValueError("Choose a displayed row.")
        row = self._rows[number - 1]
        sid = str(UUID(row["submission_id"]))
        data = self._api("GET", "/submissions/" + sid)
        if data["id"] != sid or data["revision"] != row["revision"]:
            raise RuntimeError("Submission changed. Refresh the inbox.")
        self._selected = data
        print(row["exam_title"], "• roll", row["roll_number"], "•", data["state"])
        print("Pages", [p["page_number"] for p in data["pages"] if p["is_active"]])
        print("Empty answers available for manual entry", [a["question_label"] for a in data["answers"]
              if self._empty(a)] if data["state"] == "NEEDS_REVIEW" else [])

    @staticmethod
    def _empty(a):
        return (a["mapping_status"] == "MAPPED" and not a["current_decision_id"]
                and not a["decisions"] and not a["drafts"] and not a.get("visual_review")
                and not any(r["transcript_text"].strip() or r.get("linked_ocr_run_id") for r in a["revisions"]))

    def page(self, number):
        if not self._selected:
            raise ValueError("Select a script first.")
        p, = [p for p in self._selected["pages"] if p["page_number"] == number and p["is_active"]]
        url = urljoin(ORIGIN, p["access_url"] or "")
        parsed = urlsplit(url)
        if (parsed.scheme != "https" or parsed.netloc != urlsplit(ORIGIN).netloc
                or not parsed.path.startswith("/v1/storage/local/")):
            raise ValueError("Expected a Folio signed scan link. Reload the script.")
        try:
            r = self._client.get(url)
        except httpx.HTTPError:
            raise RuntimeError("Could not load scan. Select the script again.") from None
        if not r.is_success:
            raise RuntimeError("Scan link unavailable. Select the script again to refresh.")
        with Image.open(BytesIO(r.content)) as image:
            return ImageOps.exif_transpose(image).convert("RGB")

    def save_reviewed(self, label, text, confirmation):
        old = self._selected
        if not old or old["state"] != "NEEDS_REVIEW" or not text.strip() or not label:
            raise ValueError("Select an ungraded paper in NEEDS_REVIEW and enter verified text.")
        if confirmation != "SAVE " + label:
            raise ValueError("Confirmation does not match the question.")
        a, = [a for a in old["answers"] if a["question_label"] == label]
        if not self._empty(a):
            raise ValueError("Only empty mapped answers without previous grading can be filled.")
        current = self._api("GET", "/submissions/" + str(UUID(old["id"])))
        if any(current[k] != old[k] for k in ("id", "revision", "state", "etag")):
            raise RuntimeError("Script changed. Re-select and verify it again.")
        fresh, = [item for item in current["answers"] if item["id"] == a["id"]]
        if not self._empty(fresh) or fresh["etag"] != a["etag"]:
            raise RuntimeError("Answer changed. Review again.")
        self._selected = None
        saved = self._api("PATCH", "/answers/" + str(UUID(a["id"])) + "/text", json={
            "transcript_text": text, "expected_etag": a["etag"],
            "edit_reason": "Teacher verified Colab transcription against original scan"})
        if saved["revisions"][-1]["transcript_text"] != text:
            raise RuntimeError("Check the saved text in Folio.")
        print("Saved", label, "as teacher-reviewed text. No marks submitted. Re-select for another answer.")
