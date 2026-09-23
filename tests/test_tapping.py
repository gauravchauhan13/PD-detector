import numpy as np
import pytest

from finger_tapping.feature_extractor import extract_tapping_features
from finger_tapping.measurement import LandmarkFrame, normalized_thumb_index_distance
from finger_tapping.signal_processing import derivative
from finger_tapping.tap_detector import detect_taps


def test_normalized_landmark_distance_is_not_reported_as_centimeters() -> None:
    frame = LandmarkFrame(
        timestamp=0.0,
        frame_number=1,
        handedness="Right",
        thumb_tip=(0.0, 0.0, 0.0),
        index_tip=(0.3, 0.4, 0.0),
        wrist=(0.0, 0.0, 0.0),
        index_mcp=(0.0, 0.0, 0.0),
        middle_mcp=(0.0, 1.0, 0.0),
    )

    raw, normalized = normalized_thumb_index_distance(frame)

    assert raw == pytest.approx(0.5)
    assert normalized == pytest.approx(0.5)


def test_derivative_uses_irregular_timestamps() -> None:
    timestamps = np.array([0.0, 0.5, 1.5, 3.0])
    values = 2.0 * timestamps + 1.0

    assert np.allclose(derivative(timestamps, values), 2.0)


def test_periodic_signal_produces_taps_and_features() -> None:
    timestamps = np.linspace(0.0, 9.0, 1801)
    distance = 1.0 - 0.35 * (0.5 + 0.5 * np.cos(2 * np.pi * timestamps))
    detection = detect_taps(
        timestamps,
        distance,
        minimum_interval_seconds=0.5,
        prominence=0.05,
    )

    features = extract_tapping_features(timestamps, distance, detection)

    assert features["tap_count"] == 8
    assert features["tap_frequency"] == pytest.approx(8 / 9)
    assert features["mean_amplitude"] > 0.3
    assert features["mean_iti"] == pytest.approx(1.0, abs=0.01)
    assert features["hesitation_count"] == 0


def test_decreasing_amplitude_is_measured() -> None:
    timestamps = np.linspace(0.0, 8.0, 1601)
    envelope = np.linspace(1.0, 0.3, len(timestamps))
    distance = 1.0 - 0.35 * envelope * (0.5 + 0.5 * np.cos(2 * np.pi * timestamps))
    detection = detect_taps(
        timestamps,
        distance,
        minimum_interval_seconds=0.5,
        prominence=0.02,
    )

    features = extract_tapping_features(timestamps, distance, detection)

    assert features["amplitude_decrement_percent"] > 0
    assert features["amplitude_slope"] < 0
