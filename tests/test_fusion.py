"""Unit and integration tests for Late Fusion Engine, Bilateral Tapping, and Quality Control."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pytest
import numpy as np
from inference.fusion import fuse, compute_bilateral_tapping_features, LOW_THRESHOLD, HIGH_THRESHOLD
from inference.facial import predict_facial, status as facial_status
from preprocessing.quality_control import check_tapping_quality, check_drawing_quality, check_facial_quality
from features.tapping import FEATURE_NAMES, SCREENING_FEATURE_NAMES
from inference.tapping import predict_full


def test_tapping_feature_order_and_completeness():
    """Verify that tapping model uses strictly 15-D perspective-invariant features."""
    f = {k: 1.0 for k in FEATURE_NAMES}
    res = predict_full(f)
    assert len(res["feature_vector"]) == len(SCREENING_FEATURE_NAMES)
    assert res["feature_names"] == SCREENING_FEATURE_NAMES
    assert 0.0 <= res["screening_score"] <= 1.0
    assert 0 <= res["motor_impairment_score"] <= 3


def test_tapping_missing_features_handled():
    """Verify missing features default to 0.0 safely without NaN."""
    res = predict_full({})
    assert res["screening_score"] is not None
    assert not np.isnan(res["screening_score"])
    assert res["motor_impairment_score"] in (0, 1, 2, 3)


def test_bilateral_tapping_asymmetry_and_aggregation():
    """Verify bilateral hand aggregation computes max, mean, min, and asymmetry correctly."""
    left = {"screening_score": 0.80, "likelihood": 0.80, "features": {"rate": 2.0}}
    right = {"screening_score": 0.30, "likelihood": 0.30, "features": {"rate": 3.8}}
    bi = compute_bilateral_tapping_features(left, right)

    assert bi["bilateral_tested"] is True
    assert bi["tap_max"] == 0.80
    assert bi["tap_min"] == 0.30
    assert bi["tap_mean"] == 0.55
    assert bi["tap_asymmetry"] == 0.50
    assert bi["worse_hand"] == "Left"
    assert bi["better_hand"] == "Right"
    # Weighted composite: 0.55*0.80 + 0.35*0.55 + 0.10*0.50 = 0.44 + 0.1925 + 0.05 = 0.6825
    assert abs(bi["score"] - 0.6825) < 1e-3


def test_unilateral_tapping_handled():
    """Verify unilateral tapping (left-only or right-only) does not throw and marks bilateral as false."""
    left_only = compute_bilateral_tapping_features({"screening_score": 0.65}, None)
    assert left_only["bilateral_tested"] is False
    assert left_only["score"] == 0.65
    assert left_only["tap_asymmetry"] is None
    assert left_only["worse_hand"] == "Left"

    right_only = compute_bilateral_tapping_features(None, {"screening_score": 0.42})
    assert right_only["bilateral_tested"] is False
    assert right_only["score"] == 0.42
    assert right_only["worse_hand"] == "Right"


def test_fusion_all_modalities_unavailable():
    """When no modalities are available, fusion returns unavailable status gracefully."""
    res = fuse()
    assert res["risk_level"] == "unavailable"
    assert res["combined"] is None
    assert res["assessment_type"] == "No assessments completed"
    assert len(res["reasons"]) == 0
    assert len(res["recommendations"]) > 0


def test_fusion_tapping_only_assessment():
    """Verify single-modality tapping produces honest single-modality metadata."""
    res = fuse(left={"screening_score": 0.30, "ml_score": 0, "features": {"rate": 3.5, "decrement_pct": 5.0, "n_taps": 10}})
    assert res["risk_level"] == "low"
    assert "Single-Modality Finger Tapping" in res["assessment_type"]
    assert any("Drawing" in m for m in res["missing_modalities"])
    assert res["combined"] == 0.30
    assert "single modality" in res["executive_summary"].lower()


def test_fusion_drawing_only_assessment():
    """Verify single-modality drawing produces correct single-modality classification."""
    res = fuse(draw={"drawing_model_score": 0.72, "kind": "spiral"})
    assert res["risk_level"] == "elevated"
    assert res["assessment_type"] == "Single-Modality Drawing Screening"
    assert "Finger Tapping" in res["missing_modalities"]
    assert res["combined"] == 0.72


def test_fusion_bimodal_integration():
    """Incompatible tasks must retain independent outputs."""
    res = fuse(
        left={"screening_score": 0.70, "ml_score": 2, "features": {"rate": 2.0, "decrement_pct": 25.0, "n_taps": 10}},
        right={"screening_score": 0.60, "ml_score": 1, "features": {"rate": 2.4, "decrement_pct": 18.0, "n_taps": 10}},
        draw={"drawing_model_score": 0.68, "kind": "spiral"}
    )
    assert res["combined"] is None
    assert res["risk_level"] == "unavailable"
    assert res["modalities"]["drawing"]["drawing_model_score"] == 0.68
    assert res["modalities"]["left"]["screening_score"] == 0.70


def test_fusion_threshold_indeterminate_region():
    """Verify values between 0.45 and 0.62 fall into the Indeterminate / Borderline pattern."""
    res = fuse(left={"screening_score": 0.52, "ml_score": 1, "features": {"rate": 2.5, "decrement_pct": 17.0, "n_taps": 10}})
    assert res["risk_level"] == "indeterminate"
    assert "Indeterminate" in res["label"]
    assert LOW_THRESHOLD <= res["combined"] < HIGH_THRESHOLD


def test_fusion_future_facial_interface():
    """Verify future facial interface integrates cleanly into multimodal fusion schema."""
    facial_contract = predict_facial([[0.0] * 3] * 50)
    assert facial_contract["available"] is False
    assert "quality" in facial_contract

    # Simulate future active facial modality
    mock_facial = {
        "available": True,
        "calibrated_score": 0.65,
        "raw_score": 0.70,
        "quality": {"passed": True}
    }
    res = fuse(
        left={"screening_score": 0.60, "features": {"rate": 2.8}},
        draw={"drawing_model_score": 0.65, "kind": "spiral"},
        facial=mock_facial
    )
    assert res["combined"] is None
    assert "Facial Expression Analysis" in res["available_modalities"]


def test_quality_control_rejections():
    """Verify that quality control rejects corrupt or truncated inputs."""
    # Tapping QC
    tap_qc_bad_frames = check_tapping_quality([[0.0, 1, 2, 3, 4, 5, 6, 7, 8]] * 5)
    assert tap_qc_bad_frames.passed is False
    assert tap_qc_bad_frames.code == "INSUFFICIENT_FRAMES"

    tap_qc_implausible_rate = check_tapping_quality(
        [[i * 50.0, 1, 2, 3, 4, 5, 6, 7, 8] for i in range(50)],
        features={"n_taps": 10, "rate": 18.0, "amp_max": 0.8}
    )
    assert tap_qc_implausible_rate.passed is False
    assert tap_qc_implausible_rate.code == "RATE_OUT_OF_BOUNDS"

    # Drawing QC
    draw_qc_empty = check_drawing_quality(b"")
    assert draw_qc_empty.passed is False
    assert draw_qc_empty.code == "EMPTY_PAYLOAD"

    # Blank white image (no drawing strokes)
    blank_png = np.full((120, 120, 3), 255, dtype=np.uint8)
    draw_qc_blank = check_drawing_quality(blank_png)
    assert draw_qc_blank.passed is False
    assert draw_qc_blank.code in ("LOW_CONTRAST", "EMPTY_OR_SPARSE_DRAWING")


def test_no_nan_or_inf_in_reports():
    """Ensure extreme or zero inputs never propagate NaN or Inf into reports."""
    f_zeros = {k: 0.0 for k in FEATURE_NAMES}
    res_tap = predict_full(f_zeros)
    assert not np.isnan(res_tap["screening_score"])
    assert not np.isinf(res_tap["screening_score"])

    report = fuse(left={"screening_score": 0.0, "features": f_zeros}, draw={"drawing_model_score": 0.0})
    assert report["combined"] is None
    assert report["modalities"]["left"]["screening_score"] == 0.0
