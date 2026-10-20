import sys; from pathlib import Path; sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from fastapi.testclient import TestClient
from features.tapping import analyze
from dashboard.api import app

def synth(n=10, rate=4.0, decay=0.0, pause_at=None, fps=30):
    """Synthetic normalized-distance traces turned into landmark rows (testing the detector only)."""
    times, t = [], 0.5
    for i in range(n):
        times.append(t); t += 1 / rate + (1.2 if pause_at == i else 0)
    T = np.arange(0, t + 0.5, 1 / fps); d = np.full(len(T), 0.1)
    for i, tp in enumerate(times):
        a = 0.9 * (1 - decay * i / (n - 1)); d += a * np.exp(-((T - tp) / 0.06) ** 2)
    rows = [[ti * 1000, 0, 0, d_, 0, 0, 0, 0, 1.0] for ti, d_ in zip(T, d)]
    return [[r[0], 0, 0, r[3], 0, 0, 0, 0, 1.0] for r in rows]

def test_normal():
    r = analyze(synth()); assert r["features"]["n_taps"] == 10 and r["rule_score"] <= 1
def test_decrement():
    r = analyze(synth(decay=0.6)); assert r["features"]["decrement_pct"] > 25 and r["rule_score"] >= 2
def test_pause():
    r = analyze(synth(pause_at=5)); assert r["features"]["arrests"] >= 1 and r["rule_score"] >= 3
def test_noise_not_counted():
    rows = [[i * 33, 0, 0, 0.1 + 0.01 * np.random.rand(), 0, 0, 0, 0, 1.0] for i in range(150)]
    assert analyze(rows)["features"]["n_taps"] == 0
def test_api():
    c = TestClient(app); assert c.get("/api/status").status_code == 200
    r = c.post("/api/tapping", json={"session_id": "t", "hand": "left", "frames": synth()}).json()
    assert r["model_trained"] is True and 0 <= r["ml_score"] <= 3 and 0.0 <= r["likelihood"] <= 1.0
    f = c.get("/api/final/t").json(); assert f["combined"] is not None and "AI Screening Result:" in f["label"]
    assert c.get("/").status_code == 200

def test_unlimited_taps():
    r = analyze(synth(n=25), target=0)
    assert r["features"]["n_taps"] == 25 and r["complete"] and r["features_ml"]["n_taps"] == 10 and r["rule_score"] <= 1
def test_target_not_reached():
    assert analyze(synth(n=6), target=10)["rule_score"] >= 3

def test_palm_cm_scaling():
    r1 = analyze(synth(), palm_cm=8.5)
    r2 = analyze(synth(), palm_cm=10.0)
    assert "amp_mean_cm" in r1["features"]
    assert "amp_max_cm" in r1["features"]
    assert r1["features"]["amp_mean_cm"] > 0
    # Scaling by 10.0 cm vs 8.5 cm should scale cm amplitudes proportionally
    ratio = r2["features"]["amp_mean_cm"] / r1["features"]["amp_mean_cm"]
    assert abs(ratio - (10.0 / 8.5)) < 1e-4

def test_api_with_palm_cm():
    c = TestClient(app)
    r = c.post("/api/tapping", json={"session_id": "t2", "hand": "right", "frames": synth(), "palm_cm": 9.5}).json()
    assert r["features"]["amp_mean_cm"] > 0

def test_final_clinical_report_reasons():
    c = TestClient(app)
    # Post tapping session with amplitude decrement and motor hesitation
    c.post("/api/tapping", json={"session_id": "rep_test", "hand": "right", "frames": synth(decay=0.5, pause_at=4)})
    f = c.get("/api/final/rep_test").json()
    assert "AI Screening Result:" in f["label"]
    assert f["combined"] is not None
    assert f["risk_level"] in ("low", "indeterminate", "elevated")
    assert isinstance(f["executive_summary"], str) and len(f["executive_summary"]) > 20
    assert isinstance(f["reasons"], list) and len(f["reasons"]) >= 2
    assert "category" in f["reasons"][0]
    assert "rationale" in f["reasons"][0]
    assert "severity" in f["reasons"][0]
    assert isinstance(f["recommendations"], list) and len(f["recommendations"]) >= 1

def test_tapping_video_api_validation():
    c = TestClient(app)
    # Invalid hand
    resp = c.post("/api/tapping/video", data={"session_id": "vid_test", "hand": "invalid"}, files={"file": ("v.mp4", b"dummy content", "video/mp4")})
    assert resp.status_code == 400
    # Empty / corrupted video
    resp2 = c.post("/api/tapping/video", data={"session_id": "vid_test", "hand": "auto"}, files={"file": ("v.mp4", b"invalid video bytes", "video/mp4")})
    assert resp2.status_code == 422

def test_tapping_video_api_with_sample():
    sample_video = Path("E:/PD/HUBU-FIS_FT/videos_FIS/videos/CONTROL01_DCHA.mp4")
    if not sample_video.exists():
        return
    c = TestClient(app)
    with open(sample_video, "rb") as vf:
        resp = c.post("/api/tapping/video", data={"session_id": "sample_vid_sess", "hand": "auto", "target": 10}, files={"file": ("CONTROL01_DCHA.mp4", vf, "video/mp4")})
    assert resp.status_code == 200
    r = resp.json()
    assert r["model_trained"] is True
    assert r["hand"] == "right"  # DCHA is Spanish for Right
    assert 0 <= r["ml_score"] <= 3
    assert 0.0 <= r["likelihood"] <= 1.0
    assert r["features"]["n_taps"] >= 5
    assert r["source"] == "video"


