import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fastapi import FastAPI, File, Form, UploadFile, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel
from features.tapping import analyze
from inference import tapping as tap, drawing as draw
from inference.fusion import fuse
from utils.common import DISCLAIMER

app = FastAPI(title="Parkinson's AI Screening (research only)")
SESS: dict = {}
STATIC = Path(__file__).parent / "static"
print(">>> SERVING FROM:", STATIC / "index.html", flush=True)

class TapIn(BaseModel):
    session_id: str
    hand: str
    frames: list[list[float]]
    target: int = 10   # 0 = unlimited
    palm_cm: float = 8.5

@app.get("/")
def home(): return FileResponse(STATIC / "index.html", headers={"Cache-Control": "no-store"})

@app.get("/api/status")
def status():
    return {"drawing": draw.status(), "tapping": tap.status(), "disclaimer": DISCLAIMER}

@app.post("/api/tapping")
def tapping(b: TapIn):
    if b.hand not in ("left", "right"): raise HTTPException(400, "hand must be left/right")
    try: r = analyze(b.frames, b.target, palm_cm=b.palm_cm)
    except ValueError as e: raise HTTPException(422, str(e))
    ml, lik = tap.predict(r["features_ml"])
    r.update(hand=b.hand, ai_score_rule=r["rule_score"], ml_score=ml, likelihood=lik, model_trained=tap.status()["trained"])
    SESS.setdefault(b.session_id, {})[b.hand] = {"likelihood": lik, "rule": r["rule_score"], "ml": ml}
    return r

@app.post("/api/drawing")
async def drawing(session_id: str = Form(...), kind: str = Form(...), file: UploadFile = File(...)):
    if kind not in ("spiral", "triangle", "square", "wave"): raise HTTPException(400, "bad kind")
    if kind != "spiral":
        return {"supported": False, "message": "No public training data for this shape: experimental, no trained prediction."}
    try: r = draw.predict(await file.read())
    except ValueError as e: raise HTTPException(422, str(e))
    if r is None: return {"supported": True, "trained": False, "message": "Model not trained"}
    SESS.setdefault(session_id, {})["drawing"] = r["probability"]
    return {"supported": True, "trained": True, **r}

@app.get("/api/final/{sid}")
def final(sid: str):
    s = SESS.get(sid, {})
    out = fuse((s.get("left") or {}).get("likelihood"), (s.get("right") or {}).get("likelihood"), s.get("drawing"))
    out["disclaimer"] = DISCLAIMER; return out
