"""Stateless inference module for Finger Tapping kinematics.
Integrates:
1. Binary PD Screening Model: Calibrated probability of Parkinsonian motor pattern.
2. Motor Severity Model: MDS-UPDRS Item 3.4 motor impairment rating (0-3).
"""
import json
from pathlib import Path
from typing import Dict, Any, Tuple, Optional
import numpy as np
import joblib

from features.tapping import FEATURE_NAMES
from utils.common import ROOT

TAP_DIR = ROOT / "models/tapping"
SCREENING_MODEL_PATH = TAP_DIR / "screening_clf.joblib"
CALIBRATOR_PATH = TAP_DIR / "calibrator.joblib"
SEVERITY_MODEL_PATH = TAP_DIR / "severity_rf.joblib"
LEGACY_RF_PATH = TAP_DIR / "rf.joblib"
META_PATH = TAP_DIR / "meta.json"

_screening_clf = None
_calibrator = None
_severity_rf = None


def _load_models():
    global _screening_clf, _calibrator, _severity_rf
    if _screening_clf is None and SCREENING_MODEL_PATH.exists():
        _screening_clf = joblib.load(SCREENING_MODEL_PATH)
    if _calibrator is None and CALIBRATOR_PATH.exists():
        _calibrator = joblib.load(CALIBRATOR_PATH)
    if _severity_rf is None:
        if SEVERITY_MODEL_PATH.exists():
            _severity_rf = joblib.load(SEVERITY_MODEL_PATH)
        elif LEGACY_RF_PATH.exists():
            _severity_rf = joblib.load(LEGACY_RF_PATH)


def status() -> Dict[str, Any]:
    meta = json.loads(META_PATH.read_text()) if META_PATH.exists() else None
    return {
        "trained": SCREENING_MODEL_PATH.exists() or LEGACY_RF_PATH.exists(),
        "has_screening_model": SCREENING_MODEL_PATH.exists(),
        "has_calibrator": CALIBRATOR_PATH.exists(),
        "has_severity_model": (SEVERITY_MODEL_PATH.exists() or LEGACY_RF_PATH.exists()),
        "metrics": meta
    }


def predict_full(features: Dict[str, Any]) -> Dict[str, Any]:
    """Computes comprehensive tapping motor screening and severity predictions.
    
    Returns:
        screening_score: Calibrated probability of PD-associated motor pattern (0.0 to 1.0).
        raw_screening_score: Uncalibrated probability from binary model.
        motor_impairment_score: Discrete MDS-UPDRS Item 3.4 rating (0=Normal, 1=Slight, 2=Mild, 3=Moderate/Severe).
        motor_severity_probs: Probability distribution across motor severity classes [P(0), P(1), P(2), P(3)].
        expected_severity: Expected value across severity classes.
        feature_vector: 17-D numerical features used in inference.
    """
    _load_models()
    feat_vec = [float(features.get(k, 0.0)) for k in FEATURE_NAMES]
    X = np.array([feat_vec], dtype=float)

    # 1. Binary screening prediction
    screening_score = None
    raw_screening_score = None
    if _screening_clf is not None:
        raw_p = float(_screening_clf.predict_proba(X)[0, 1])
        raw_screening_score = round(raw_p, 4)
        if _calibrator is not None:
            cal_p = float(_calibrator.predict_proba([[raw_p]])[0, 1])
            screening_score = round(float(np.clip(cal_p, 0.0, 1.0)), 4)
        else:
            screening_score = raw_screening_score

    # 2. MDS-UPDRS Motor severity rating
    motor_impairment_score = None
    severity_probs = {}
    expected_severity = None
    if _severity_rf is not None:
        p_sev = _severity_rf.predict_proba(X)[0]
        classes = list(_severity_rf.classes_)
        motor_impairment_score = int(classes[int(np.argmax(p_sev))])
        severity_probs = {int(c): round(float(prob), 4) for c, prob in zip(classes, p_sev)}
        expected_severity = round(float(sum(int(c) * prob for c, prob in zip(classes, p_sev))), 2)

        # Fallback screening score if dedicated screening model is not loaded
        if screening_score is None and 0 in classes:
            c0_idx = classes.index(0)
            screening_score = round(float(1.0 - p_sev[c0_idx]), 4)
            raw_screening_score = screening_score

    return {
        "screening_score": screening_score,
        "raw_screening_score": raw_screening_score,
        "motor_impairment_score": motor_impairment_score,
        "motor_severity_probs": severity_probs,
        "expected_severity": expected_severity,
        "feature_names": FEATURE_NAMES,
        "feature_vector": feat_vec
    }


def predict(f: Dict[str, Any]) -> Tuple[Optional[int], Optional[float]]:
    """Legacy compatibility signature: returns (motor_impairment_score, screening_score)."""
    res = predict_full(f)
    return res["motor_impairment_score"], res["screening_score"]
