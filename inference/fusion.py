"""Legacy single-task reports. Cross-target prediction fusion is unavailable."""
from typing import Dict, Any, Optional, List, Tuple
import numpy as np

# Operating boundaries derived from 5-fold subject-grouped CV (Tapping) & Val split (Drawing)
# Tapping (ExtraTrees_bal): Thr 0.45 -> Sens: 76.1%, Spec: 66.2%; Thr 0.60 -> Spec: 90.1%, PPV: 93.3%
# Drawing (TempScale T=1.86): Thr 0.45 -> Sens: 83.3%, Spec: 91.7%; Thr 0.60 -> Sens: 66.7%, Spec: 100.0%
LOW_THRESHOLD = 0.45
HIGH_THRESHOLD = 0.60

def compute_bilateral_tapping_features(
    left_data: Optional[Dict[str, Any]],
    right_data: Optional[Dict[str, Any]]
) -> Dict[str, Any]:
    """Extracts bilateral tapping features (max, mean, min, asymmetry) and derives a composite tapping score."""
    p_left = None
    p_right = None

    if left_data:
        p_left = left_data.get("screening_score")
        if p_left is None:
            p_left = left_data.get("likelihood")  # fallback compatibility

    if right_data:
        p_right = right_data.get("screening_score")
        if p_right is None:
            p_right = right_data.get("likelihood")  # fallback compatibility

    if p_left is not None and p_right is not None:
        tap_max = max(p_left, p_right)
        tap_mean = (p_left + p_right) / 2.0
        tap_min = min(p_left, p_right)
        tap_asym = abs(p_left - p_right)
        worse_hand = "Left" if p_left >= p_right else "Right"
        better_hand = "Right" if worse_hand == "Left" else "Left"

        # Bilateral composite score: captures unilateral onset (worst hand) while incorporating bilateral average & asymmetry
        composite_score = round(0.55 * tap_max + 0.35 * tap_mean + 0.10 * tap_asym, 4)

        return {
            "score": composite_score,
            "tap_max": round(tap_max, 4),
            "tap_mean": round(tap_mean, 4),
            "tap_min": round(tap_min, 4),
            "tap_asymmetry": round(tap_asym, 4),
            "bilateral_tested": True,
            "worse_hand": worse_hand,
            "better_hand": better_hand,
            "left_score": p_left,
            "right_score": p_right,
            "summary": f"Bilateral assessment complete. Asymmetry: {tap_asym * 100:.1f}% ({worse_hand} side dominant)."
        }
    elif p_left is not None:
        return {
            "score": round(p_left, 4),
            "tap_max": round(p_left, 4),
            "tap_mean": round(p_left, 4),
            "tap_min": round(p_left, 4),
            "tap_asymmetry": None,
            "bilateral_tested": False,
            "worse_hand": "Left",
            "better_hand": None,
            "left_score": p_left,
            "right_score": None,
            "summary": "Unilateral assessment (Left hand only). Bilateral comparison unavailable."
        }
    elif p_right is not None:
        return {
            "score": round(p_right, 4),
            "tap_max": round(p_right, 4),
            "tap_mean": round(p_right, 4),
            "tap_min": round(p_right, 4),
            "tap_asymmetry": None,
            "bilateral_tested": False,
            "worse_hand": "Right",
            "better_hand": None,
            "left_score": None,
            "right_score": p_right,
            "summary": "Unilateral assessment (Right hand only). Bilateral comparison unavailable."
        }

    return {
        "score": None,
        "tap_max": None,
        "tap_mean": None,
        "tap_min": None,
        "tap_asymmetry": None,
        "bilateral_tested": False,
        "worse_hand": None,
        "better_hand": None,
        "left_score": None,
        "right_score": None,
        "summary": "No finger tapping assessments completed."
    }


def _build_tapping_reasons(hand_name, data):
    f = data.get("features") or {}
    if not f:
        return []
    reasons = []
    if "rate" in f and "n_taps" in f:
        timing = "The model uses up to the first ten taps."
        if "iti_max" in f and "iti_cv" in f:
            timing += (f" Longest interval {f['iti_max']:.2f} s. "
                       f"Interval variation {100*f['iti_cv']:.1f}%.")
        reasons.append({
            "modality": hand_name, "category": "Timing", "severity": "measured",
            "finding": f"{f['n_taps']} taps at {f['rate']:.2f} taps per second",
            "rationale": timing
        })
    if "decrement_pct" in f:
        reasons.append({
            "modality": hand_name, "category": "Movement range", "severity": "measured",
            "finding": f"Opening amplitude decreased by {f['decrement_pct']:.1f}%" if f["decrement_pct"] > 0 else "No decrease in opening amplitude",
            "rationale": "Compares the average opening of the last few taps with the first few, using up to three taps at each end."
        })
    return reasons


def _build_drawing_reasons(data):
    score = data.get("drawing_model_score", data.get("probability"))
    if score is None:
        return []
    return [{
        "modality": "Drawing",
        "category": data.get("kind", "Image").title(),
        "severity": "measured",
        "finding": f"Image model index {score*100:.0f}/100",
        "rationale": "The model processes a still image. It cannot measure pen speed or determine whether tremor is present."
    }]


def fuse(
    left: Optional[Dict[str, Any]] = None,
    right: Optional[Dict[str, Any]] = None,
    draw: Optional[Dict[str, Any]] = None,
    facial: Optional[Dict[str, Any]] = None,
    session: Optional[Dict[str, Any]] = None
) -> Dict[str, Any]:
    """Stateless multimodal late-fusion engine.
    Computes calibrated screening indices, bilateral motor features, and explainable clinical reports.
    """
    if session is not None:
        s_left = session.get("left")
        s_right = session.get("right")
        s_draw = session.get("drawing")
        s_facial = session.get("facial")
    else:
        s_left = left if isinstance(left, dict) else ({"screening_score": left} if left is not None else None)
        s_right = right if isinstance(right, dict) else ({"screening_score": right} if right is not None else None)
        s_draw = draw if isinstance(draw, dict) else ({"drawing_model_score": draw} if draw is not None else None)
        s_facial = facial if isinstance(facial, dict) else None

    # 1. Bilateral tapping integration
    bi_tap = compute_bilateral_tapping_features(s_left, s_right)
    tap_score = bi_tap["score"]

    # 2. Drawing score extraction
    draw_score = None
    if s_draw:
        draw_score = s_draw.get("drawing_model_score")
        if draw_score is None:
            draw_score = s_draw.get("probability")

    # 3. Facial score extraction (future modality)
    face_score = None
    if s_facial and s_facial.get("available"):
        face_score = s_facial.get("calibrated_score")

    # Track available and missing modalities
    available_modalities = []
    missing_modalities = []

    if s_left and s_left.get("screening_score") is not None:
        available_modalities.append("Finger Tapping (Left Hand)")
    if s_right and s_right.get("screening_score") is not None:
        available_modalities.append("Finger Tapping (Right Hand)")
    if not (s_left or s_right):
        missing_modalities.append("Finger Tapping")

    if draw_score is not None:
        available_modalities.append(f"Drawing Analysis ({s_draw.get('kind', 'spiral').capitalize()})")
    else:
        missing_modalities.append("Shape Drawing")

    if face_score is not None:
        available_modalities.append("Facial Expression Analysis")
    else:
        missing_modalities.append("Facial Expression Analysis (Future Modality)")

    # Handle total unavailability
    if tap_score is None and draw_score is None and face_score is None:
        return {
            "combined": None,
            "risk_level": "unavailable",
            "label": "Unavailable: No completed assessments found.",
            "assessment_type": "No assessments completed",
            "available_modalities": [],
            "missing_modalities": missing_modalities,
            "learned_fusion_status": "Not executed: inputs unavailable.",
            "executive_summary": "No modality predictions available to generate multimodal screening report.",
            "reasons": [],
            "recommendations": ["Complete a finger tapping test or shape drawing assessment to generate report."],
            "note": "Screening prototype only; does not provide a medical diagnosis."
        }

    scores = [v for v in (tap_score, draw_score, face_score) if v is not None]
    n_modalities = len(scores)
    if n_modalities > 1 or face_score is not None:
        return {
            "combined": None, "risk_level": "unavailable",
            "assessment_type": "Independent measurements",
            "available_modalities": available_modalities,
            "missing_modalities": missing_modalities,
            "modalities": {"left": s_left, "right": s_right, "drawing": s_draw, "facial": s_facial},
            "learned_fusion_status": "Unavailable. Targets differ and no paired validation is available.",
        }
    combined_score = scores[0]
    assessment_type = "Single-Modality Drawing Screening"
    if tap_score is not None:
        assessment_type = "Single-Modality Finger Tapping Screening" + (" (Bilateral)" if bi_tap["bilateral_tested"] else " (Unilateral)")

    # Historical single-task thresholds
    if combined_score < LOW_THRESHOLD:
        risk_level = "low"
        label_text = "Lower model score"
    elif combined_score < HIGH_THRESHOLD:
        risk_level = "indeterminate"
        label_text = "Indeterminate / Borderline Pattern"
    else:
        risk_level = "elevated"
        label_text = "Higher model score"

    # 7. Assemble Structured Clinical Reasons
    reasons = []

    # Bilateral Asymmetry card (if bilateral tapping tested)
    asymmetry_data = None
    if bi_tap["bilateral_tested"]:
        diff = bi_tap["tap_asymmetry"]
        asymmetry_data = {
            "detected": diff >= 0.20,
            "worse_hand": bi_tap["worse_hand"],
            "difference_pct": round(diff * 100, 1),
            "summary": "Absolute difference between the two hand scores."
        }
        reasons.append({
            "modality": "Both hands", "category": "Comparison", "severity": "measured",
            "finding": f"The two model scores differ by {diff*100:.1f} points out of 100.",
            "rationale": "Compare the traces and recording conditions for each hand."
        })

    # Add hand-specific reasons
    if s_left:
        reasons.extend(_build_tapping_reasons("Left Hand", s_left))
    if s_right:
        reasons.extend(_build_tapping_reasons("Right Hand", s_right))
    if s_draw:
        reasons.extend(_build_drawing_reasons(s_draw))

    # Describe only the tasks actually measured.
    scope = "a single modality" if n_modalities == 1 else f"{n_modalities} modalities"
    executive_summary = (
        f"The research index is {combined_score * 100:.0f}/100 across {scope}. "
        "The bands describe model output. They cannot estimate your chance of Parkinson's disease."
    )
    recommendations = [
        "Check the recorded tap count and drawing preview before interpreting the scores.",
        "Repeat any task affected by tracking loss or an incomplete trace.",
        "The combined index uses experimental weights and has no clinical validation."
    ]

    # 9. Structure Separate Screening and Severity Findings
    findings = {
        "screening": {
            "combined_score": combined_score,
            "tapping_composite": tap_score,
            "tapping_bilateral_features": bi_tap,
            "drawing_score": draw_score,
            "facial_score": face_score,
            "thresholds": {
                "low_risk": LOW_THRESHOLD,
                "high_risk": HIGH_THRESHOLD
            }
        },
        "motor_severity": {
            "left_hand": {
                "motor_impairment_score": s_left.get("ml_score") if s_left else None,
                "severity_probs": s_left.get("motor_severity_probs") if s_left else None,
                "rule_score": s_left.get("rule") if s_left else None
            } if s_left else None,
            "right_hand": {
                "motor_impairment_score": s_right.get("ml_score") if s_right else None,
                "severity_probs": s_right.get("motor_severity_probs") if s_right else None,
                "rule_score": s_right.get("rule") if s_right else None
            } if s_right else None,
            "drawing_non_clinical_index": s_draw.get("visual_irregularity_index") if s_draw else None
        },
        "asymmetry": asymmetry_data
    }

    return {
        "combined": combined_score,
        "screening_score": combined_score,
        "tapping": tap_score,
        "drawing": draw_score,
        "facial": face_score,
        "risk_level": risk_level,
        "label": "AI Screening Result: " + label_text,
        "assessment_type": assessment_type,
        "available_modalities": available_modalities,
        "missing_modalities": missing_modalities,
        "learned_fusion_status": (
            "Pending matched multimodal cohort dataset (zero artificial cross-pairing allowed). "
            "Current score represents an uncertainty-aware calibrated baseline fusion."
        ),
        "executive_summary": executive_summary,
        "reasons": reasons,
        "findings": findings,
        "recommendations": recommendations,
        "note": "Screening research tool only; does not establish or exclude a clinical diagnosis of Parkinson's disease."
    }
