import json
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from dashboard import main
from evaluation import release_registry


@pytest.mark.parametrize(
    "patch",
    [
        {"status": "live"},
        {"sha256": "f"},
        {"sources": {}},
        {"target": "joint probability"},
        {"id": "bad-id"},
        {"input": ""},
    ],
)
def test_registry_fields(patch):
    row = main.catalog()[0]
    with pytest.raises(ValueError):
        main.validate_catalog([row | patch])
    with pytest.raises(ValueError):
        main.validate_catalog([row, row])


def test_no_model_substitution(monkeypatch):
    def missing(_):
        raise FileNotFoundError("missing model")

    monkeypatch.setattr(release_registry, "sha", missing)
    # In public builds, use a minimal in-memory manifest. No model file is deserialized.
    from unittest.mock import patch

    source = Path.read_text

    def stub(p, *a, **kw):
        if p.name == "run.json":
            return json.dumps(dict(status="completed", id="a", checkpoint="x"))
        if p.name == "registry.csv":
            return "id,included,checkpoint\na,True,x\n"
        if p.name == "a.json":
            return '{"id":"a"}'
        return source(p, *a, **kw)

    with patch.object(Path, "read_text", stub):
        with pytest.raises(FileNotFoundError):
            release_registry.collect()
        monkeypatch.setattr(release_registry, "sha", lambda _: "different")
        with pytest.raises(ValueError):
            release_registry.collect()
    assert main.readiness()["live_predictions"] is False


def test_services_down(monkeypatch):
    class Down:
        def connect(self):
            raise RuntimeError("sensitive error")

    monkeypatch.setattr(main, "LOCAL_ONLY", False)
    monkeypatch.setattr(main, "engine", Down())
    with TestClient(main.app) as c:
        for route in ["ready", "health"]:
            r = c.get("/api/v1/" + route)
            assert r.status_code == 503 and "sensitive" not in r.text
        assert c.get("/api/v1/models").json()["fusion"] is False


def test_pdf_no_image_processing(monkeypatch):
    # Deny both affected entry points even if PIL has been imported by another test.
    for mod in ["PIL.ImageMath", "PIL._imagingmath"]:
        monkeypatch.setitem(sys.modules, mod, None)
    import PIL.Image

    def forbidden(*args, **kw):
        raise AssertionError("Server decoded an image")

    monkeypatch.setattr(PIL.Image, "open", forbidden)
    body = dict(
        id="71bff9f0-feba-4eb5-a313-921fe39ea2be",
        date="2026-01-01T00:00:00Z",
        kind="Line",
        values={"Length (px)": 70},
        points=[[10, 10, True], [80, 10, False]],
        synthetic=True,
    )
    with TestClient(main.app) as c:
        assert c.post("/api/v1/report", json={"current": body}).content.startswith(
            b"%PDF"
        )
        for mime in ["image/tiff", "image/png", "application/octet-stream"]:
            assert (
                c.post(
                    "/api/v1/report", content=b"invalid", headers={"Content-Type": mime}
                ).status_code
                == 415
            )
        assert (
            c.post(
                "/api/v1/report",
                content=b"{",
                headers={"Content-Type": "application/json"},
            ).status_code
            == 422
        )
