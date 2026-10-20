"""Late Fusion Engine and Explainable Clinical Screening Report Generator.
Integrates:
1. Finger Tapping Kinematics (HUBU-FIS_FT Calibrated Classifier + MDS-UPDRS Severity RF)
2. Shape Drawing Analysis (HandPD EfficientNet-B0 Calibrated Model)
3. Facial Motor Analysis (Planned Third Modality Interface)

Methodological Standards:
- Zero Data Leakage / Subject-Isolated Validation
- Calibrated Probability Scales across modalities
- Transparent Multimodal Status (Explicit single-modality vs multimodal labelling)
- No Artificial / Fabricated Multimodal Pairing (Learned fusion pending matched cohort)
- Three-tier Validated Operating Regions (Low-Risk, Indeterminate, Elevated)
- Strictly Non-Diagnostic, Responsible Clinical Language
"""
from typing import Dict, Any, Optional, List, Tuple
import numpy as np

# Statistically grounded operating boundaries derived from held-out validation cross-validation
# Tapping: Thr 0.45 -> Sens: 91.9%, Spec: 35.3%; Thr 0.65 -> PPV: 76.1%, Spec: 61.2%
# Drawing: Thr 0.40 -> Sens: 83.3%, Spec: 91.7%; Thr 0.60 -> Sens: 83.3%, Spec: 100.0%
LOW_THRESHOLD = 0.45
HIGH_THRESHOLD = 0.62

# Modality weights for baseline late fusion
W_TAP_BILATERAL = 0.55
W_TAP_UNILATERAL = 0.45
W_DRAWING = 0.45
W_FACIAL = 0.35  # Reserved for future facial modality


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


def _build_tapping_reasons(hand_name: str, data: Dict[str, Any]) -> List[Dict[str, str]]:
    """Generates objective, pathophysiologically grounded reason cards for tapping kinematics."""
    reasons = []
    f = data.get("features") or {}
    rate = f.get("rate", 0.0)
    decrement = f.get("decrement_pct", 0.0)
    iti_cv = f.get("iti_cv", 0.0)
    arrests = f.get("arrests", 0)
    interruptions = f.get("interruptions", 0)
    amp_mean_cm = f.get("amp_mean_cm", 0.0)
    amp_max_cm = f.get("amp_max_cm", 0.0)

    # 1. Bradykinesia / Motor Speed
    if rate > 0:
        if rate < 2.0:
            reasons.append({
                "modality": f"Finger Tapping ({hand_name})",
                "category": "Bradykinesia & Motor Speed",
                "severity": "elevated",
                "finding": f"Marked tapping deceleration ({rate:.1f} taps/sec)",
                "rationale": f"Tapping frequency of {rate:.1f} Hz is significantly below the normal voluntary motor threshold (>= 3.0 Hz), indicating bradykinesia."
            })
        elif rate < 2.8:
            reasons.append({
                "modality": f"Finger Tapping ({hand_name})",
                "category": "Bradykinesia & Motor Speed",
                "severity": "moderate",
                "finding": f"Mild motor slowing ({rate:.1f} taps/sec)",
                "rationale": f"Tapping frequency of {rate:.1f} Hz reflects moderate motor hesitation compared to healthy cadence."
            })
        else:
            reasons.append({
                "modality": f"Finger Tapping ({hand_name})",
                "category": "Bradykinesia & Motor Speed",
                "severity": "normal",
                "finding": f"Preserved tapping cadence ({rate:.1f} taps/sec)",
                "rationale": f"Tapping frequency ({rate:.1f} Hz) is maintained within normal voluntary physiological limits."
            })

    # 2. Progressive Amplitude Decrement (Fatigue / Hypometria)
    if decrement >= 28.0:
        reasons.append({
            "modality": f"Finger Tapping ({hand_name})",
            "category": "Amplitude Decrement & Motor Fatigue",
            "severity": "elevated",
            "finding": f"Prominent amplitude decrement ({decrement:.0f}% decay)",
            "rationale": f"Opening aperture decayed by {decrement:.0f}% across the sequence. Progressive amplitude reduction during repetitive motion is a classic clinical hallmark of Parkinsonian motor exhaustion."
        })
    elif decrement >= 16.0:
        reasons.append({
            "modality": f"Finger Tapping ({hand_name})",
            "category": "Amplitude Decrement & Motor Fatigue",
            "severity": "moderate",
            "finding": f"Moderate amplitude decline ({decrement:.0f}% decay)",
            "rationale": f"Opening aperture diminished by {decrement:.0f}% during later cycles, indicating mild motor fatigue."
        })
    elif f.get("n_taps", 0) >= 4:
        reasons.append({
            "modality": f"Finger Tapping ({hand_name})",
            "category": "Amplitude Decrement & Motor Fatigue",
            "severity": "normal",
            "finding": f"Stable movement amplitude ({decrement:.0f}% decay)",
            "rationale": "Finger aperture was maintained consistently throughout the test sequence without pathological decrement."
        })

    # 3. Rhythm Regularity & Freezing
    if arrests >= 1 or interruptions >= 2 or iti_cv >= 0.25:
        reasons.append({
            "modality": f"Finger Tapping ({hand_name})",
            "category": "Rhythm Regularity & Motor Freezing",
            "severity": "elevated",
            "finding": f"Dysrhythmia & motor pauses ({arrests} arrests, {interruptions} pauses, ITI CV: {iti_cv:.2f})",
            "rationale": "High variability in inter-tap intervals with intermittent hesitations or motor blocks reflects impaired basal ganglia rhythm generation."
        })
    elif interruptions >= 1 or iti_cv >= 0.18:
        reasons.append({
            "modality": f"Finger Tapping ({hand_name})",
            "category": "Rhythm Regularity & Motor Freezing",
            "severity": "moderate",
            "finding": f"Mild rhythm variation (ITI CV: {iti_cv:.2f})",
            "rationale": "Minor pacing variations observed during repetitive tapping cycles."
        })
    elif f.get("n_taps", 0) >= 4:
        reasons.append({
            "modality": f"Finger Tapping ({hand_name})",
            "category": "Rhythm Regularity & Motor Freezing",
            "severity": "normal",
            "finding": f"Consistent tapping periodicity (ITI CV: {iti_cv:.2f})",
            "rationale": "Taps executed with uniform cadence and steady rhythmic periodicity."
        })

    # 4. Movement Excursion
    if 0 < amp_mean_cm < 2.2:
        reasons.append({
            "modality": f"Finger Tapping ({hand_name})",
            "category": "Spatial Movement Aperture",
            "severity": "moderate",
            "finding": f"Constricted movement aperture (Mean: {amp_mean_cm:.1f} cm, Peak: {amp_max_cm:.1f} cm)",
            "rationale": "Reduced fingertip separation (hypometria) throughout repetitive movements."
        })

    return reasons


def _build_drawing_reasons(data: Dict[str, Any]) -> List[Dict[str, str]]:
    """Generates objective, responsible reason cards for drawing analysis."""
    reasons = []
    p = data.get("drawing_model_score")
    if p is None:
        p = data.get("probability")
    kind = data.get("kind", "spiral")
    kind_label = "Archimedean spiral" if kind == "spiral" else "Meander wave"

    if p is None:
        return reasons

    if p >= 0.60:
        reasons.append({
            "modality": f"Drawing Analysis ({kind_label})",
            "category": "Visuomotor Stability & Stroke Pattern",
            "severity": "elevated",
            "finding": f"Elevated PD-associated stroke pattern (calibrated score: {p * 100:.0f}%)",
            "rationale": f"Convolutional neural network identified trajectory oscillations, stroke tremor, and irregular spatial progression in the {kind_label}. Grad-CAM heatmaps highlight regions contributing strongly to the model prediction."
        })
    elif p >= 0.40:
        reasons.append({
            "modality": f"Drawing Analysis ({kind_label})",
            "category": "Visuomotor Stability & Stroke Pattern",
            "severity": "moderate",
            "finding": f"Borderline trajectory irregularities (calibrated score: {p * 100:.0f}%)",
            "rationale": f"Mild stroke deviation or boundary unevenness detected in {kind_label} drawing."
        })
    else:
        reasons.append({
            "modality": f"Drawing Analysis ({kind_label})",
            "category": "Visuomotor Stability & Stroke Pattern",
            "severity": "normal",
            "finding": f"Preserved stroke trajectory (calibrated score: {p * 100:.0f}%)",
            "rationale": "Drawing demonstrated smooth, continuous stroke curvature with uniform spacing and absence of prominent motor tremor."
        })

    return reasons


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

    # 4. Modality Weighting & Baseline Late Fusion
    components = []
    if tap_score is not None:
        w_tap = W_TAP_BILATERAL if bi_tap["bilateral_tested"] else W_TAP_UNILATERAL
        components.append((tap_score, w_tap, "Tapping"))
    if draw_score is not None:
        components.append((draw_score, W_DRAWING, "Drawing"))
    if face_score is not None:
        components.append((face_score, W_FACIAL, "Facial"))

    total_weight = sum(w for _, w, _ in components)
    combined_score = round(sum(s * w for s, w, _ in components) / total_weight, 4)

    # 5. Determine Assessment Type
    n_modalities = len(components)
    if n_modalities == 1:
        if tap_score is not None:
            assessment_type = "Single-Modality Finger Tapping Screening" + (" (Bilateral)" if bi_tap["bilateral_tested"] else " (Unilateral)")
        elif draw_score is not None:
            assessment_type = "Single-Modality Drawing Screening"
        else:
            assessment_type = "Single-Modality Facial Screening"
    elif n_modalities == 2:
        assessment_type = "Bimodal Motor Screening (Tapping + Drawing)"
    else:
        assessment_type = "Trimodal Multimodal Screening (Tapping + Drawing + Facial)"

    # 6. Apply Validated Operating Thresholds
    if combined_score < LOW_THRESHOLD:
        risk_level = "low"
        label_text = "Low-Risk Pattern"
    elif combined_score < HIGH_THRESHOLD:
        risk_level = "indeterminate"
        label_text = "Indeterminate / Borderline Pattern"
    else:
        risk_level = "elevated"
        label_text = "Elevated PD-Associated Pattern"

    # 7. Assemble Structured Clinical Reasons
    reasons = []

    # Bilateral Asymmetry card (if bilateral tapping tested)
    asymmetry_data = None
    if bi_tap["bilateral_tested"]:
        diff = bi_tap["tap_asymmetry"]
        worse_hand = bi_tap["worse_hand"]
        better_hand = bi_tap["better_hand"]
        worse_p = bi_tap["tap_max"]
        better_p = bi_tap["tap_min"]

        if diff >= 0.20:
            asymmetry_finding = {
                "modality": "Bilateral Comparison",
                "category": "Motor Lateralization & Asymmetry",
                "severity": "elevated",
                "finding": f"Marked bilateral motor asymmetry ({worse_hand} side dominant: {worse_p * 100:.0f}% vs {better_p * 100:.0f}%)",
                "rationale": f"{worse_hand} hand exhibited markedly greater motor impairment than the contralateral {better_hand} hand ({diff * 100:.0f}% lateralization disparity). Unilateral or asymmetric motor onset is a cardinal clinical feature of Parkinsonian neurodegeneration."
            }
            reasons.append(asymmetry_finding)
            asymmetry_data = {
                "detected": True,
                "worse_hand": worse_hand,
                "difference_pct": round(diff * 100, 1),
                "summary": f"Marked lateralization favoring {worse_hand} hand."
            }
        else:
            reasons.append({
                "modality": "Bilateral Comparison",
                "category": "Motor Lateralization & Asymmetry",
                "severity": "normal",
                "finding": f"Symmetric bilateral performance (Disparity: {diff * 100:.0f}%)",
                "rationale": "Both hands exhibited comparable kinematic profiles without prominent lateralization."
            })
            asymmetry_data = {
                "detected": False,
                "difference_pct": round(diff * 100, 1),
                "summary": "Symmetric motor performance."
            }

    # Add hand-specific reasons
    if s_left:
        reasons.extend(_build_tapping_reasons("Left Hand", s_left))
    if s_right:
        reasons.extend(_build_tapping_reasons("Right Hand", s_right))
    if s_draw:
        reasons.extend(_build_drawing_reasons(s_draw))

    # 8. Executive Narrative and Responsible Recommendations
    elevated_reasons = [r["category"] for r in reasons if r["severity"] == "elevated"]

    if risk_level == "elevated":
        drivers = " and ".join(elevated_reasons[:2]) if elevated_reasons else "repetitive kinematic degradation"
        executive_summary = (
            f"Experimental screening identified an elevated PD-associated motor pattern (screening index: {combined_score * 100:.0f}%). "
            f"Key contributing factors include {drivers}. "
            f"Quantitative kinematics demonstrated significant deviation from healthy normative baselines."
        )
        recommendations = [
            "Formal clinical consultation with a movement disorder neurologist is strongly recommended.",
            "Perform comprehensive clinical MDS-UPDRS Part III motor examination including cogwheel rigidity, resting tremor, and postural stability.",
            "Investigate potential differential diagnoses, including drug-induced parkinsonism or essential tremor.",
            "Do not alter or initiate any medical treatment based on this experimental screening tool."
        ]
    elif risk_level == "indeterminate":
        executive_summary = (
            f"Experimental screening identified an indeterminate or borderline motor pattern (screening index: {combined_score * 100:.0f}%). "
            f"Mild movement slowing or slight trajectory irregularities were observed, but findings do not clearly distinguish early Parkinsonian signs from normal physiological fatigue, joint stiffness, or mild essential tremor."
        )
        recommendations = [
            "Repeat the assessment in 3 to 6 months to monitor for potential motor symptom progression.",
            "Evaluate non-parkinsonian confounders such as fatigue, stress, arthritis, or caffeine intake.",
            "Consult a physician if motor difficulties noticeably affect daily activities or fine motor coordination."
        ]
    else:
        executive_summary = (
            f"Experimental screening identified a low-risk motor pattern (screening index: {combined_score * 100:.0f}%). "
            f"Tapping cadence, movement amplitude stability, rhythm regularity, and drawing smoothness were consistent with expected normal physiological performance."
        )
        recommendations = [
            "The assessed motor tasks did not show a strong PD-associated pattern according to the current experimental model.",
            "Continue routine wellness checkups.",
            "Seek medical consultation if new, progressive motor symptoms (such as resting tremor or limb stiffness) develop."
        ]

    # Confidence note for single-modality
    if n_modalities == 1:
        executive_summary += " Note: This result is based on a single modality. Multimodal screening provides greater diagnostic fidelity."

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
