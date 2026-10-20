"""Late fusion of per-module probabilities. Weights are ASSUMPTIONS (no paired public data exists)."""
W_TAP, W_DRAW = 0.5, 0.5
LOW, HIGH = 0.35, 0.60  # replace with validation-derived thresholds

def fuse(left, right, draw):
    tap = [p for p in (left, right) if p is not None]
    tap_p = max(tap) if tap else None  # worse side drives tapping evidence
    parts = [(p, w) for p, w in ((tap_p, W_TAP), (draw, W_DRAW)) if p is not None]
    if not parts:
        return {"combined": None, "label": "Unavailable: trained models are not connected (model not trained)."}
    c = sum(p * w for p, w in parts) / sum(w for _, w in parts)
    label = "Low-Risk Pattern" if c < LOW else "Indeterminate Pattern" if c < HIGH else "Elevated Risk Pattern"
    return {"tapping": tap_p, "drawing": draw, "combined": c, "label": "AI Screening Result: " + label,
            "note": "Screening pattern only; not a diagnosis."}
