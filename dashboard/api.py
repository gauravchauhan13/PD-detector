import sys
import tempfile
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fastapi import FastAPI, File, Form, UploadFile, HTTPException
from dashboard.main import app as neurotrace
from pydantic import BaseModel

from features.tapping import analyze
from preprocessing.extract_landmarks import video_to_frames
from preprocessing.quality_control import check_tapping_quality
from inference import tapping as tap, drawing as draw, facial as face

from inference.fusion import fuse
from utils.common import DISCLAIMER

app = FastAPI(title="Parkinson's AI Screening (research only)")
SESS: dict = {}



class TapIn(BaseModel):
    session_id: str
    hand: str
    frames: list[list[float]]
    target: int = 10   # 0 = unlimited
    palm_cm: float = 8.5


@app.get("/api/status")
def status():
    return {
        "drawing": draw.status(),
        "tapping": tap.status(),
        "facial": face.status(),
        "disclaimer": DISCLAIMER
    }


@app.post("/api/tapping")
def tapping(b: TapIn):
    if b.hand not in ("left", "right"):
        raise HTTPException(400, "hand must be left/right")
    try:
        r = analyze(b.frames, b.target, palm_cm=b.palm_cm)
    except ValueError as e:
        raise HTTPException(422, str(e))

    # Quality Control Gate
    qc = check_tapping_quality(b.frames, r["features"])
    if not qc.passed:
        raise HTTPException(422, qc.message)

    pred = tap.predict_full(r["features_ml"])
    r.update(
        disclaimer=DISCLAIMER,
        hand=b.hand,
        ai_score_rule=r["rule_score"],
        ml_score=pred["motor_impairment_score"],
        motor_impairment_score=pred["motor_impairment_score"],
        motor_severity_probs=pred["motor_severity_probs"],
        screening_score=pred["screening_score"],
        raw_screening_score=pred["raw_screening_score"],
        likelihood=pred["screening_score"],  # backward compatibility
        quality=qc.to_dict(),
        model_trained=tap.status()["trained"]
    )
    SESS.setdefault(b.session_id, {})[b.hand] = {
        "screening_score": pred["screening_score"],
        "raw_screening_score": pred["raw_screening_score"],
        "motor_impairment_score": pred["motor_impairment_score"],
        "motor_severity_probs": pred["motor_severity_probs"],
        "likelihood": pred["screening_score"],  # legacy
        "ml": pred["motor_impairment_score"],   # legacy
        "ml_score": pred["motor_impairment_score"],
        "rule": r["rule_score"],
        "features": r["features"],
        "complete": r["complete"],
        "quality": qc.to_dict()
    }
    return r


@app.post("/api/tapping/video")
async def tapping_video(
    session_id: str = Form(...),
    hand: str = Form("auto"),
    target: int = Form(10),
    palm_cm: float = Form(8.5),
    file: UploadFile = File(...)
):
    if hand not in ("auto", "left", "right"):
        raise HTTPException(400, "hand must be 'auto', 'left', or 'right'")
    suffix = Path(file.filename or "video.mp4").suffix or ".mp4"
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp_path = Path(tmp.name)
        content = await file.read()
        tmp.write(content)
    try:
        rows, detected_hand = video_to_frames(tmp_path, return_hand=True)
        if len(rows) < 20:
            raise HTTPException(422, "Video has too few detectable hand frames (need at least 20). Ensure the hand and fingers are clearly visible.")
        eff_hand = detected_hand if hand == "auto" else hand
        r = analyze(rows, target, palm_cm=palm_cm)

        # Quality Control Gate
        qc = check_tapping_quality(rows, r["features"])
        if not qc.passed:
            raise HTTPException(422, qc.message)

        pred = tap.predict_full(r["features_ml"])
        r.update(
            disclaimer=DISCLAIMER,
            hand=eff_hand,
            detected_hand=detected_hand,
            ai_score_rule=r["rule_score"],
            ml_score=pred["motor_impairment_score"],
            motor_impairment_score=pred["motor_impairment_score"],
            motor_severity_probs=pred["motor_severity_probs"],
            screening_score=pred["screening_score"],
            raw_screening_score=pred["raw_screening_score"],
            likelihood=pred["screening_score"],  # backward compatibility
            quality=qc.to_dict(),
            model_trained=tap.status()["trained"],
            source="video"
        )
        SESS.setdefault(session_id, {})[eff_hand] = {
            "screening_score": pred["screening_score"],
            "raw_screening_score": pred["raw_screening_score"],
            "motor_impairment_score": pred["motor_impairment_score"],
            "motor_severity_probs": pred["motor_severity_probs"],
            "likelihood": pred["screening_score"],  # legacy
            "ml": pred["motor_impairment_score"],   # legacy
            "ml_score": pred["motor_impairment_score"],
            "rule": r["rule_score"],
            "features": r["features"],
            "complete": r["complete"],
            "quality": qc.to_dict()
        }
        return r
    except ValueError as e:
        raise HTTPException(422, str(e))
    finally:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except Exception:
                pass


@app.post("/api/drawing")
async def drawing(session_id: str = Form(...), kind: str = Form(...), file: UploadFile = File(...)):
    if kind not in ("spiral", "wave"):
        raise HTTPException(400, f"Unsupported drawing shape '{kind}'. Only 'spiral' and 'wave' are supported.")
    try:
        r = draw.predict(await file.read())
    except ValueError as e:
        raise HTTPException(422, str(e))
    if r is None:
        return {"supported": True, "trained": False, "message": "Model not trained"}

    SESS.setdefault(session_id, {})["drawing"] = {
        "drawing_model_score": r["drawing_model_score"],
        "raw_score": r["raw_score"],
        "probability": r["drawing_model_score"],  # legacy compatibility
        "score": r["score"],
        "visual_irregularity_index": r["visual_irregularity_index"],
        "kind": kind,
        "quality": r.get("quality")
    }
    return {"supported": True, "trained": True, "kind": kind, "disclaimer": DISCLAIMER, **r}


@app.get("/api/final/{sid}")
def final(sid: str):
    s = SESS.get(sid, {})
    out = fuse(session=s)
    out["disclaimer"] = DISCLAIMER
    return out


# Keep old local launch commands usable. Deploy dashboard.main only.
app.mount("/", neurotrace)
