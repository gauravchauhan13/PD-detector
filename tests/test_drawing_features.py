import pandas as pd
import pytest

from shape_drawing.feature_extractor import extract_drawing_features


def test_extract_drawing_features_uses_timestamp_scale_and_sensor_fields() -> None:
    trajectory = pd.DataFrame(
        {
            "x": [0.0, 3.0, 3.0],
            "y": [0.0, 4.0, 8.0],
            "timestamp": [1000, 1100, 1200],
            "pressure": [10, 20, 30],
            "grip_angle": [90, 95, 100],
        }
    )

    features = extract_drawing_features(trajectory)

    assert features["timestamp_scale"] == "milliseconds"
    assert features["duration_seconds"] == pytest.approx(0.2)
    assert features["path_length"] == pytest.approx(9.0)
    assert features["mean_velocity"] == pytest.approx(45.0)
    assert features["pressure_mean"] == pytest.approx(20.0)
    assert features["grip_angle_range"] == pytest.approx(10.0)


def test_extract_drawing_features_rejects_short_or_static_time_series() -> None:
    with pytest.raises(ValueError, match="at least two"):
        extract_drawing_features(pd.DataFrame({"x": [1], "y": [2], "timestamp": [3]}))

    with pytest.raises(ValueError, match="increasing"):
        extract_drawing_features(
            pd.DataFrame({"x": [1, 2], "y": [2, 3], "timestamp": [3, 3]})
        )
