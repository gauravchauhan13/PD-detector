"""10-tap detection + feature extraction + rule-based AI Finger Tapping Motor Score (0-4, NOT MDS-UPDRS)."""
import numpy as np
from scipy.signal import find_peaks, savgol_filter

FS = 50  # resample rate (Hz)
FEATURE_NAMES = ["n_taps", "duration", "rate", "iti_mean", "iti_min", "iti_max", "iti_cv",
                 "amp_mean", "amp_max", "amp_min", "amp_cv", "decrement_pct", "amp_slope",
                 "interruptions", "longest_pause", "arrests", "onset_tap"]

def build_signal(frames):
    """frames: rows [t_ms, x4,y4, x8,y8, x0,y0, x9,y9] (aspect-corrected). Returns t(s), thumb-index dist / hand size."""
    a = np.asarray(frames, float)
    if a.ndim != 2 or a.shape[0] < 20:
        raise ValueError("Too few frames")
    t = (a[:, 0] - a[0, 0]) / 1000.0
    d = np.hypot(a[:, 1] - a[:, 3], a[:, 2] - a[:, 4])
    s = np.maximum(np.hypot(a[:, 5] - a[:, 7], a[:, 6] - a[:, 8]), 1e-6)
    return t, d / s

def detect_taps(t, sig, max_taps=None):
    tt = np.arange(0, t[-1], 1 / FS)
    x = np.interp(tt, t, sig)
    xs = savgol_filter(x, max(int(0.12 * FS) | 1, 5), 2)
    rng = float(xs.max() - xs.min())
    if rng < 0.12:
        return tt, xs, [], []
    pk, _ = find_peaks(xs, prominence=max(0.12 * rng, 0.05), distance=int(0.12 * FS))
    pk = list(pk[:max_taps]) if max_taps else list(pk)
    amps = []
    for i, p in enumerate(pk):
        l0 = pk[i - 1] if i else 0
        r1 = pk[i + 1] if i + 1 < len(pk) else len(xs)
        base = (xs[l0:p + 1].min() + xs[p:r1].min()) / 2
        amps.append(float(xs[p] - base))
    return tt, xs, pk, amps

def _onset(amp):
    ref = amp[0]
    for k in range(1, len(amp)):
        if amp[k] < 0.8 * ref and np.mean(amp[k:]) < 0.8 * ref:
            return k + 1  # 1-based tap number
    return 0

def extract_features(tt, pk, amps, palm_cm=8.5):
    n = len(pk)
    f = dict.fromkeys(FEATURE_NAMES, 0.0)
    f["n_taps"] = n
    if n < 2:
        f["amp_mean_cm"] = 0.0
        f["amp_max_cm"] = 0.0
        f["amp_min_cm"] = 0.0
        return f, [], []
    times = tt[pk]
    iti = np.diff(times)
    amp = np.array(amps)
    med = float(np.median(iti))
    f.update(duration=float(times[-1] - times[0]), rate=float((n - 1) / (times[-1] - times[0])),
             iti_mean=float(iti.mean()), iti_min=float(iti.min()), iti_max=float(iti.max()),
             iti_cv=float(iti.std() / iti.mean()), amp_mean=float(amp.mean()), amp_max=float(amp.max()),
             amp_min=float(amp.min()), amp_cv=float(amp.std() / amp.mean()),
             longest_pause=float(iti.max()))
    k = min(3, n // 2)
    f["decrement_pct"] = float(max(0.0, (amp[:k].mean() - amp[-k:].mean()) / amp[:k].mean() * 100))
    f["amp_slope"] = float(np.polyfit(np.arange(n), amp / amp[0], 1)[0] * 100)  # % of first tap per tap
    f["interruptions"] = int((iti > 1.5 * med).sum())
    f["arrests"] = int((iti > 2.0 * med).sum())
    f["onset_tap"] = _onset(amp)
    f["amp_mean_cm"] = float(amp.mean() * palm_cm)
    f["amp_max_cm"] = float(amp.max() * palm_cm)
    f["amp_min_cm"] = float(amp.min() * palm_cm)
    return f, iti.tolist(), (amp / amp[0] * 100).tolist()

def rule_score(f, target=10):
    """Heuristic, configurable thresholds (NOT validated). Counts are normalised per 10 taps so any tap count works.
    target=0/None means unlimited (patient decides)."""
    n = f["n_taps"]
    if n < 3: return 4
    scale = 10.0 / n if n > 10 else 1.0
    s = []
    i = f["interruptions"] * scale; s.append(0 if i == 0 else 1 if i <= 2 else 2 if i <= 5 else 3)
    if f["arrests"] >= 1: s.append(3)
    r = f["rate"]; s.append(0 if r >= 3.5 else 1 if r >= 2.5 else 2 if r >= 1.8 else 3 if r >= 1.0 else 4)
    o = f["onset_tap"]; fr = o / n
    s.append(0 if o == 0 else 1 if fr >= 0.8 else 2 if fr >= 0.5 else 3)
    if target and n < target: s.append(3)
    return int(max(s))

def analyze(frames, target=10, palm_cm=8.5):
    """Detects ALL taps (no cap). features_ml uses only the first 10 taps so it matches how the ML model was trained."""
    t, sig = build_signal(frames)
    tt, xs, pk, amps = detect_taps(t, sig)
    f, iti, amp_pct = extract_features(tt, pk, amps, palm_cm=palm_cm)
    f10, _, _ = extract_features(tt, pk[:10], amps[:10], palm_cm=palm_cm)
    step = 2
    return {"features": f, "features_ml": f10, "rule_score": rule_score(f, target), "iti": iti, "amp_pct": amp_pct,
            "complete": (f["n_taps"] >= target) if target else f["n_taps"] >= 3,
            "signal": {"t": tt[::step].round(3).tolist(), "y": xs[::step].round(4).tolist(),
                       "peaks_t": [round(float(tt[p]), 3) for p in pk]}}
