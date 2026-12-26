from fastapi.testclient import TestClient

from dashboard import main


def test_limiter_and_no_raw_media(monkeypatch):
    monkeypatch.setattr(main, "limiter", main.Limit())
    with TestClient(main.app) as c:
        assert "frame-ancestors 'none'" in c.get("/").headers["content-security-policy"]
        route = "/api/v1/report"
        assert (
            c.post(
                route, content=b"raw", headers={"content-type": "video/mp4"}
            ).status_code
            == 415
        )
        for _ in range(29):
            assert c.post(route, json={}).status_code == 422
        assert c.post(route, json={}).status_code == 429
        assert c.get("/api/v1/models").json()["fusion"] is False
    q = main.Limit()
    assert all(q.allow("a", "/api/v1/accounts", 1) for _ in range(10))
    assert not q.allow("a", "/api/v1/accounts", 2)
    assert q.allow("b", "/api/v1/accounts", 2)
    assert q.allow("a", "/api/v1/accounts", 61)


def test_strict_consent():
    import uuid

    import pytest
    from pydantic import ValidationError

    session = dict(
        id=str(uuid.uuid4()),
        date="2026-01-01T00:00:00Z",
        kind="Line",
        values={"Length (px)": 55},
        synthetic=False,
    )
    for v in [1, False, "true", None]:
        with pytest.raises(ValidationError):
            main.Save(consent=v, session=session)
    assert main.Save(consent=True, session=session).consent
