"""Tracking quality metrics and interpretation gates."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class TrackingQuality:
    valid_frames: int
    expected_frames: int
    missing_frames: int
    effective_fps: float
    detection_percentage: float
    continuity_percentage: float
    valid_taps: int
    signal_range: float
    signal_variance: float
    category: str
    usable: bool


def assess_tracking_quality(
    timestamps: np.ndarray,
    *,
    expected_frames: int | None = None,
    valid_taps: int = 0,
    target_fps: float = 30.0,
    signal: np.ndarray | None = None,
) -> TrackingQuality:
    """Classify timestamped tracking before displaying interpretation.

    ``expected_frames`` should be the number of camera frames during recording.
    When unavailable, valid samples are used as a conservative lower bound and
    the missing-frame estimate is reported as zero rather than fabricated.
    """

    time = np.asarray(timestamps, dtype=float)
    if time.ndim != 1 or len(time) == 0 or np.any(~np.isfinite(time)):
        raise ValueError("timestamps must be a non-empty finite one-dimensional array")
    if np.any(np.diff(time) <= 0):
        raise ValueError("timestamps must be strictly increasing")
    if valid_taps < 0 or target_fps <= 0:
        raise ValueError("valid_taps must be non-negative and target_fps must be positive")

    duration = float(time[-1] - time[0])
    expected = max(len(time), int(round(duration * target_fps)) + 1) if expected_frames is None else expected_frames
    if expected < len(time):
        raise ValueError("expected_frames cannot be lower than valid samples")
    intervals = np.diff(time)
    median_interval = float(np.median(intervals)) if len(intervals) else 1.0 / target_fps
    continuity = float(np.mean(intervals <= median_interval * 2.5)) if len(intervals) else 1.0
    detection_percentage = len(time) / expected * 100.0 if expected else 0.0
    fps = (len(time) - 1) / duration if duration > 0 else 0.0
    missing = expected - len(time)
    signal_values = time if signal is None else np.asarray(signal, dtype=float)
    if signal_values.ndim != 1 or len(signal_values) != len(time) or np.any(~np.isfinite(signal_values)):
        raise ValueError("signal must be a finite one-dimensional array matching timestamps")
    signal_range = float(np.ptp(signal_values))
    signal_variance = float(np.var(signal_values))
    continuity_percentage = continuity * 100.0
    has_motion = signal_range > 1e-3 and signal_variance > 1e-8
    if detection_percentage >= 85 and continuity_percentage >= 85 and fps >= target_fps * 0.5 and valid_taps >= 3 and has_motion:
        category, usable = "GOOD", True
    elif detection_percentage >= 60 and continuity_percentage >= 60 and fps >= target_fps * 0.3 and valid_taps >= 2 and has_motion:
        category, usable = "ACCEPTABLE", True
    else:
        category, usable = "POOR", False
    return TrackingQuality(
        valid_frames=len(time),
        expected_frames=expected,
        missing_frames=missing,
        effective_fps=fps,
        detection_percentage=detection_percentage,
        continuity_percentage=continuity_percentage,
        valid_taps=valid_taps,
        signal_range=signal_range,
        signal_variance=signal_variance,
        category=category,
        usable=usable,
    )
