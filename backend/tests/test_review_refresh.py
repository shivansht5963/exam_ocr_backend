from datetime import datetime, timezone

from backend.app.services import storage_service


def test_review_links_stay_stable_through_polls(tmp_path, monkeypatch):
    clock = 1800000000
    class Clock(datetime):
        @classmethod
        def now(cls, tz=None):
            return datetime.fromtimestamp(clock, timezone.utc)

    monkeypatch.setattr(storage_service, "datetime", Clock)
    storage = storage_service.LocalObjectStorageBackend(tmp_path, "fixture")
    url = storage.presign_review("original.png")
    assert url == storage.presign_get("original.png")
    clock += 11
    assert url == storage.presign_review("original.png")
    assert url != storage.presign_review("changed.png")
    assert url != storage.presign_get("original.png")
    assert storage.presign_review("short.png", 3) == storage.presign_get("short.png", 3)
    clock += 49
    assert url != storage.presign_review("original.png")
