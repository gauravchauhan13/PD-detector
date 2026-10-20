import json
import joblib
from features.tapping import FEATURE_NAMES
from utils.common import TAP_MODEL, TAP_META
_m = None
def status():
    return {"trained": TAP_MODEL.exists(), "metrics": json.loads(TAP_META.read_text()) if TAP_META.exists() else None}
def predict(f):
    """Returns (ml_score, likelihood) or (None, None) if model not trained. likelihood = P(score>=1)."""
    global _m
    if not TAP_MODEL.exists(): return None, None
    _m = _m or joblib.load(TAP_MODEL)
    p = _m.predict_proba([[f[k] for k in FEATURE_NAMES]])[0]
    cls = list(_m.classes_)
    return int(cls[p.argmax()]), (float(1 - p[cls.index(0)]) if 0 in cls else None)
