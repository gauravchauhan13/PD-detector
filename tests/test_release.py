import time

from fastapi.testclient import TestClient
from sqlalchemy import create_engine, update
from sqlalchemy.orm import Session
from sqlalchemy.pool import StaticPool

from dashboard import main


def test_registry_fails_closed(monkeypatch):
    with TestClient(main.app) as c:
        monkeypatch.setattr(main, "LOCAL_ONLY", True)
        assert c.get("/api/v1/ready").json()["inference"] == "disabled"
        assert len(c.get("/api/v1/registry").json()) >= 14
        monkeypatch.setattr(main, "STATIC", main.STATIC / "missing" / "static")
        assert c.get("/api/v1/registry").status_code == 503
        monkeypatch.setattr(main, "STATIC", main.Path(main.__file__).parent / "static")
        monkeypatch.setattr(main.Path, "read_bytes", lambda self: b"[]")
        assert c.get("/api/v1/ready").status_code == 503
        assert c.get("/api/v1/models").json()["live_predictions"] is False


def test_retention_and_provenance(monkeypatch):
    db = create_engine(
        "sqlite://", poolclass=StaticPool, connect_args={"check_same_thread": False}
    )
    monkeypatch.setattr(main, "engine", db)
    monkeypatch.setattr(main, "LOCAL_ONLY", False)
    main.Base.metadata.create_all(db)
    with TestClient(main.app) as c:
        auth = {"Authorization": "Bearer " + c.post("/api/v1/accounts").json()["key"]}
        v = {
            "Speed (px/s)": 100,
            "Duration (s)": 9,
            "Length (px)": 900,
            "Guide coverage (%)": 98,
        }
        r = dict(
            id="71bff9f0-feba-4eb5-a313-921fe39ea2be",
            kind="Wave",
            date="2026-01-01T00:00:00Z",
            values=v,
            synthetic=False,
            device="mouse",
            model="none",
            protocol="nt-motion-2",
        )
        url = "/api/v1/sessions"
        for fields in [
            dict(device="webcam"),
            dict(values={**v, "Pressure": 0.5}),
            dict(model="fake"),
            dict(values={**v, "Guide coverage (%)": 50}),
        ]:
            assert (
                c.post(
                    url, headers=auth, json=dict(consent=True, session=r | fields)
                ).status_code
                == 422
            )
        assert (
            c.post(url, headers=auth, json=dict(consent=True, session=r)).status_code
            == 200
        )
        assert c.get(url, headers=auth).json()[0]["protocol"] == "nt-motion-2"
        assert (
            c.post(
                "/api/v1/report",
                json={
                    "current": r,
                    "previous": dict(r, device="pen", date="2025-01-01T00:00:00Z"),
                },
            ).status_code
            == 422
        )
        hand = dict(
            r,
            kind="Right",
            device="webcam",
            id="c2538233-6145-48a2-94f1-015699167815",
            values={
                "FPS": 30,
                "Taps": 16,
                "Duration (s)": 8,
                "Max gap (ms)": 36,
                "Visible (%)": 99,
                "Frequency (Hz)": 2,
                "Amplitude (palms)": 0.6,
            },
        )
        assert (
            c.post(
                url + "/bundle",
                headers=auth,
                json=dict(
                    consent=True,
                    sessions=[hand, r | {"synthetic": True, "device": "synthetic"}],
                ),
            ).status_code
            == 422
        )
        assert len(c.get(url, headers=auth).json()) == 1
        assert (
            c.post(
                url + "/bundle",
                headers=auth,
                json=dict(consent=True, sessions=[hand, r]),
            ).status_code
            == 200
        )
        assert len(c.get(url, headers=auth).json()) == 2
        with Session(db) as con:
            con.execute(
                update(main.Entry).values(saved_at=int(time.time()) - 4000 * 86400)
            )
            con.commit()
        assert not c.get(url, headers=auth).json()
        assert c.post(url, headers=auth, content=b"x" * 256001).status_code == 413
