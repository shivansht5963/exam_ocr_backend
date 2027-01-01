"""Request validation before allocating GPU capacity."""
import re


def dispatch(payload, origin, guard, process):
    import httpx
    from fastapi import HTTPException

    session = payload.get("session")
    if not isinstance(session, str) or not re.fullmatch(r"folio_run_[a-zA-Z0-9_-]{43}", session):
        raise HTTPException(403)
    # Do not trust a caller-supplied origin or wake a GPU for invalid credentials.
    result = httpx.get(origin + "/v1/worker/modal-ready", timeout=10, follow_redirects=False,
                       headers={"Authorization": f"Bearer {session}"})
    if result.status_code != 204:
        raise HTTPException(403)
    if not guard.put("used", True, skip_if_exists=True):
        raise HTTPException(409)
    process.spawn(session=session)
    return {"accepted": True}
