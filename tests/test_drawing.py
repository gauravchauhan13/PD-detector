import sys, io
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import cv2, numpy as np
from fastapi.testclient import TestClient
from dashboard.api import app

def test_drawing_status():
    c = TestClient(app)
    r = c.get("/api/status").json()
    assert r["drawing"]["trained"] is True
    assert r["drawing"]["metrics"]["model"] == "EfficientNet-B0"
    assert r["drawing"]["metrics"]["val_auc"] > 0.80

def test_spiral_predict_api():
    c = TestClient(app)
    sample_path = Path("E:/PD/archive/spiral/testing/parkinson/V01PE01.png")
    if sample_path.exists():
        with open(sample_path, "rb") as f:
            resp = c.post("/api/drawing", data={"session_id": "test_spiral_sess", "kind": "spiral"}, files={"file": ("V01PE01.png", f, "image/png")})
        assert resp.status_code == 200
        data = resp.json()
        assert data["supported"] is True
        assert data["trained"] is True
        assert data["kind"] == "spiral"
        assert 0.0 <= data["probability"] <= 1.0
        assert 0 <= data["score"] <= 4
        assert "gradcam" in data and len(data["gradcam"]) > 1000

def test_wave_predict_api():
    c = TestClient(app)
    sample_path = Path("E:/PD/archive/wave/testing/parkinson/V01PO01.png")
    if not sample_path.exists():
        # Fallback to training wave sample
        sample_path = Path("E:/PD/archive/wave/training/healthy/V01HO02.png")
    if sample_path.exists():
        with open(sample_path, "rb") as f:
            resp = c.post("/api/drawing", data={"session_id": "test_wave_sess", "kind": "wave"}, files={"file": ("wave_sample.png", f, "image/png")})
        assert resp.status_code == 200
        data = resp.json()
        assert data["supported"] is True
        assert data["trained"] is True
        assert data["kind"] == "wave"
        assert 0.0 <= data["probability"] <= 1.0
        assert 0 <= data["score"] <= 4
        assert "gradcam" in data and len(data["gradcam"]) > 1000

def test_wave_canvas_blob():
    """Simulate user drawing a meander wave on the interactive HTML5 canvas."""
    c = TestClient(app)
    # Generate a synthetic 260x260 canvas wave drawing (white background, dark rounded stroke)
    canvas_img = np.full((260, 260, 3), 255, dtype=np.uint8)
    pts = []
    for x in range(20, 241, 4):
        y = int(130 + 55 * np.sin(((x - 20) / 220.0) * 4 * np.pi))
        pts.append((x, y))
    pts = np.array(pts, dtype=np.int32).reshape((-1, 1, 2))
    cv2.polylines(canvas_img, [pts], isClosed=False, color=(17, 24, 39), thickness=3, lineType=cv2.LINE_AA)
    
    _, buf = cv2.imencode(".png", canvas_img)
    bio = io.BytesIO(buf.tobytes())

    resp = c.post("/api/drawing", data={"session_id": "test_canvas_wave_sess", "kind": "wave"}, files={"file": ("canvas_drawing.png", bio, "image/png")})
    assert resp.status_code == 200
    data = resp.json()
    assert data["supported"] is True
    assert data["trained"] is True
    assert data["kind"] == "wave"
    assert 0.0 <= data["probability"] <= 1.0
    assert 0 <= data["score"] <= 4
    assert "gradcam" in data and len(data["gradcam"]) > 1000

def test_removed_shapes_rejected():
    """Triangle and square shapes have been removed and must return HTTP 400."""
    c = TestClient(app)
    dummy_png = np.full((100, 100, 3), 255, dtype=np.uint8)
    _, buf = cv2.imencode(".png", dummy_png)
    
    for bad_shape in ["triangle", "square", "circle", "zigzag", "hexagon"]:
        bio = io.BytesIO(buf.tobytes())
        resp = c.post("/api/drawing", data={"session_id": "test_bad", "kind": bad_shape}, files={"file": ("img.png", bio, "image/png")})
        assert resp.status_code == 400
        assert "Unsupported drawing shape" in resp.json()["detail"]
