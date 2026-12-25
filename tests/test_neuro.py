import uuid

import numpy as np
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine

from dashboard import main
from training.compare import binary, interval, split


@pytest.fixture()
def client(monkeypatch):
    from sqlalchemy.pool import StaticPool

    db = create_engine(
        "sqlite://", poolclass=StaticPool, connect_args={"check_same_thread": False}
    )
    monkeypatch.setattr(main, "engine", db)
    main.Base.metadata.create_all(db)
    with TestClient(main.app) as c:
        yield c
    db.dispose()


def sample():
    return dict(
        id=str(uuid.uuid4()),
        date="2026-10-10T10:00:00Z",
        kind="Right",
        synthetic=False,
        values={"FPS": 30, "Visible (%)": 95, "Taps": 16},
    )


def login(c):
    token = c.post("/api/v1/accounts").json()["key"]
    return {"Authorization": "Bearer " + token}


def test_accounts(client):
    url = "/api/v1/sessions"
    assert client.get(url).status_code in (401, 403)
    a, b = login(client), login(client)
    r = sample()
    for consent, synthetic in [(False, False), (True, True)]:
        res = client.post(
            url,
            json=dict(consent=consent, session={**r, "synthetic": synthetic}),
            headers=a,
        )
        assert res.status_code == 422
    for note in ["first", "updated"]:
        r["note"] = note
        assert (
            client.post(url, headers=a, json=dict(consent=True, session=r)).status_code
            == 200
        )
    assert client.get(url, headers=b).json() == []
    history = client.get(url, headers=a).json()
    assert len(history) == 1 and history[0]["note"] == "updated"
    item = url + "/" + r["id"]
    assert client.delete(item, headers=b).status_code == 204
    assert len(client.get(url, headers=a).json()) == 1
    assert client.delete(item, headers=a).status_code == 204
    assert client.get(url, headers=a).json() == []
    assert client.delete("/api/v1/accounts", headers=a).status_code == 204
    assert client.get(url, headers=a).status_code == 401


def test_pdf(client):
    r = sample()
    url = "/api/v1/report"
    prev = {**r, "date": "2026-09-10T10:00:00Z"}
    res = client.post(url, json=dict(current=r, previous=prev))
    assert (
        res.content.startswith(b"%PDF")
        and res.headers["content-type"] == "application/pdf"
    )
    for patch in [dict(kind="Left"), dict(synthetic=True), dict(date=r["date"])]:
        assert (
            client.post(
                url, json=dict(current=r, previous={**prev, **patch})
            ).status_code
            == 422
        )
    r.update(
        kind="Line",
        points=[[0, 2, True], [200, 350, False]],
        values={"Length (px)": 150},
    )
    assert client.post(url, json=dict(current=r)).content.startswith(b"%PDF")
    hand = sample()
    combo = client.post(url, json=dict(current=r, hands=[hand]))
    assert combo.status_code == 200 and b"/Count 2" in combo.content
    assert client.post(url, json=dict(current=r, hands=[hand, hand])).status_code == 422
    assert (
        client.post(
            url, json=dict(current=r, hands=[{**hand, "synthetic": True}])
        ).status_code
        == 422
    )
    for patch in [
        dict(points=[[900, 1, True]]),
        dict(kind="Circle"),
        dict(values={}),
        dict(raw="sensitive"),
        dict(values={"Length (px)": 3}),
    ]:
        res = client.post(url, json=dict(current={**r, **patch}))
        assert res.status_code == 422 and "sensitive" not in res.text


def test_assets(client, monkeypatch):
    assert "NeuroTrace" in client.get("/").text
    assert client.get("/api/v1/health").status_code == 200
    assert client.get("/static/neuro.mjs").status_code == 200
    assert client.get("/static/app.js").status_code == 404
    assert client.get("/api/v1/models").json()["offline_metrics"]
    monkeypatch.setattr(main, "STATIC", main.STATIC / "absent")
    assert not client.get("/api/v1/models").json()["offline_metrics"]


def test_grouping():
    groups = np.repeat(np.arange(60), 2)
    y = groups % 2
    a, b, c = split(y, groups)
    assert (
        set(groups[a]).isdisjoint(groups[b])
        and set(groups[b]).isdisjoint(groups[c])
        and set(groups[a]).isdisjoint(groups[c])
    )
    assert interval(groups, np.ones(len(y))) == [1, 1]
    assert binary(y, y, groups)["specificity"] == 1
    with pytest.raises(ValueError):
        split(y, np.array([None] * len(y)))
    with pytest.raises(ValueError):
        split(y * 0, groups)


def test_integrity():
    from evaluation.registry import verify
    from training.compare import digest

    path = main.STATIC / "bench" / "examples.json"
    verify(path, digest(path))
    with pytest.raises(ValueError):
        verify(path, "wrong")


def test_preview_mode(client, monkeypatch):
    monkeypatch.setattr(main, "LOCAL_ONLY", True)
    assert client.get("/api/v1/health").json()["storage"] == "browser"
    assert not client.get("/api/v1/models").json()["server_storage"]
    assert client.post("/api/v1/accounts").status_code == 404
    assert client.get("/api/v1/sessions").status_code == 404
    assert client.post("/api/v1/report", json={"current": sample()}).content.startswith(
        b"%PDF"
    )
