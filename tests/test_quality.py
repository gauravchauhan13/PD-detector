import numpy as np
import pytest

from finger_tapping.quality import assess_tracking_quality


def test_good_tracking_is_usable() -> None:
    timestamps = np.arange(0.0, 10.0, 1 / 30)

    quality = assess_tracking_quality(timestamps, expected_frames=len(timestamps), valid_taps=8)

    assert quality.category == "GOOD"
    assert quality.usable is True
    assert quality.missing_frames == 0


def test_sparse_tracking_is_rejected() -> None:
    timestamps = np.array([0.0, 0.1, 0.2, 2.0])

    quality = assess_tracking_quality(timestamps, expected_frames=60, valid_taps=1)

    assert quality.category == "POOR"
    assert quality.usable is False
    assert quality.missing_frames == 56


def test_quality_rejects_duplicate_timestamps() -> None:
    with pytest.raises(ValueError, match="strictly increasing"):
        assess_tracking_quality(np.array([0.0, 0.1, 0.1]), valid_taps=3)
