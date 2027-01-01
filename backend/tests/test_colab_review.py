from uuid import UUID

import anyio
import httpx
import pytest
from sqlalchemy import select

from backend.app.db.models import ExamRoster
from backend.tests.conftest import auth_headers
from backend.tests.test_m4_m5_submissions_grading_release import (
    _AsyncClientBridgeTransport, _create_and_publish_exam, _get_class_and_subject, _upload_ready_png,
)
from worker.colab_review import Review


@pytest.mark.anyio
async def test_interactive_review(client, teacher_auth, test_settings, db_session):
    token = teacher_auth["access_token"]
    headers = auth_headers(token)
    cls, subject = await _get_class_and_subject(client, token)
    pub = await _create_and_publish_exam(
        client, token, class_id=cls, subject_id=subject, title="Science",
        total_marks="2.0", capture_mode="ORDINARY_PAPER",
        questions=[dict(label="Q1", prompt_text="Explain growth", reference_text="Water and light",
                        max_marks="2.0", criteria=[dict(id="c1", description="Inputs", max_marks="2.0")])])
    roster = await db_session.scalar(select(ExamRoster).where(
        ExamRoster.exam_version_id == UUID(pub["exam_version"]["id"])))
    media = await _upload_ready_png(client, token)
    resp = await client.post("/v1/exams/"+pub["exam"]["id"]+"/submissions",headers=headers,
                             json={"exam_roster_id":str(roster.id)})
    sub = "/v1/submissions/"+resp.json()["id"]
    assert (await client.put(sub+"/pages",headers=headers,json={"media_ids":[media]})).is_success
    assert (await client.post(sub+"/manual",headers=headers,json={"reason":"Local test"})).is_success
    bridge = _AsyncClientBridgeTransport(client)

    def check():
        review = Review(bridge)
        try:
            review.login("teacher@demo.school", test_settings.SEED_TEACHER_PASSWORD)
            review.inbox()
            review.select(1)
            assert review.page(1).size == (120,160)
            with pytest.raises(ValueError):
                review.save_reviewed("Q1", "Water","SAVE Q2")
            review.save_reviewed("Q1", "Water and light","SAVE Q1")
            review.inbox()
            review.select(1)
            with pytest.raises(ValueError):
                review.save_reviewed("Q1", "Other","SAVE Q1")
        finally:
            review.close()

    await anyio.to_thread.run_sync(check)
    answer, = (await client.get(sub,headers=headers)).json()["answers"]
    assert answer["revisions"][-1]["transcript_text"] == "Water and light"
    assert not answer["decisions"]


def test_no_worker_or_foreign_urls():
    review = Review(httpx.MockTransport(lambda _:pytest.fail("unexpected request")))
    try:
        review._selected = {"pages":[{"page_number":1,"is_active":True,
                                     "access_url":"https://example.org/v1/storage/local/test"}]}
        with pytest.raises(ValueError):
            review.page(1)
        for state in ("PROCESSING","APPROVED","NEEDS_INPUT"):
            review._selected = {"state":state}
            with pytest.raises(ValueError):
                review.save_reviewed("Q1","A","SAVE Q1")
    finally:
        review.close()
