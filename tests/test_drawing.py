import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fastapi.testclient import TestClient
from dashboard.api import app

def test_drawing_status():
    c = TestClient(app)
    r = c.get("/api/status").json()
    assert r["drawing"]["trained"] is True
    assert r["drawing"]["metrics"]["model"] == "EfficientNet-B0"
    assert r["drawing"]["metrics"]["val_auc"] > 0.80

def test_drawing_predict_api():
    c = TestClient(app)
    # Use real sample from archive
    sample_path = Path("E:/PD/archive/spiral/testing/parkinson/V01PE01.png")
    if sample_path.exists():
        with open(sample_path, "rb") as f:
            resp = c.post("/api/drawing", data={"session_id": "test_draw_sess", "kind": "spiral"}, files={"file": ("V01PE01.png", f, "image/png")})
        assert resp.status_code == 200
        data = resp.json()
        assert data["supported"] is True
        assert data["trained"] is True
        assert 0.0 <= data["probability"] <= 1.0
        assert 0 <= data["score"] <= 4
        assert "gradcam" in data and len(data["gradcam"]) > 1000

def test_drawing_unsupported_kind():
    c = TestClient(app)
    sample_path = Path("E:/PD/archive/spiral/testing/healthy/V01HE01.png")
    if sample_path.exists():
        with open(sample_path, "rb") as f:
            resp = c.post("/api/drawing", data={"session_id": "test_s", "kind": "triangle"}, files={"file": ("t.png", f, "image/png")})
        assert resp.status_code == 200
        assert resp.json()["supported"] is False
