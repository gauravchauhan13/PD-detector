"""Objective tapping feature extraction without clinical interpretation."""

from __future__ import annotations

import numpy as np

from .signal_processing import derivative
from .tap_detector import TapDetection


def extract_tapping_features(
    timestamps: np.ndarray,
    normalized_distance: np.ndarray,
    detection: TapDetection,
    index_points: np.ndarray | None = None,
    hesitation_multiplier: float = 2.0,
) -> dict[str, float | int]:
    """Calculate measurement features from a timestamped normalized signal."""

    time = np.asarray(timestamps, dtype=float)
    distance = np.asarray(normalized_distance, dtype=float)
    if len(time) != len(distance) or len(time) < 2:
        raise ValueError("timestamps and normalized_distance must contain two or more samples")
    duration = float(time[-1] - time[0])
    if duration <= 0:
        raise ValueError("recording duration must be positive")
    normalized_velocity = derivative(time, distance)
    normalized_acceleration = derivative(time, normalized_velocity)
    velocity = normalized_velocity
    acceleration = normalized_acceleration
    if index_points is not None:
        points = np.asarray(index_points, dtype=float)
        if points.shape != (len(time), 3) or np.any(~np.isfinite(points)):
            raise ValueError("index_points must have shape (sample_count, 3) and finite values")
        vector_velocity = np.column_stack([derivative(time, points[:, axis]) for axis in range(3)])
        velocity = np.linalg.norm(vector_velocity, axis=1)
        vector_acceleration = np.column_stack([derivative(time, vector_velocity[:, axis]) for axis in range(3)])
        acceleration = np.linalg.norm(vector_acceleration, axis=1)
    amplitudes = np.asarray(detection.amplitudes, dtype=float)
    iti = np.diff(detection.tap_times)
    mean_amplitude = _mean(amplitudes)
    early = _mean(amplitudes[: max(1, len(amplitudes) // 2)])
    late = _mean(amplitudes[-max(1, len(amplitudes) // 2) :])
    slope = float(np.polyfit(np.arange(len(amplitudes)), amplitudes, 1)[0]) if len(amplitudes) > 1 else 0.0
    if hesitation_multiplier <= 1:
        raise ValueError("hesitation_multiplier must be greater than one")
    hesitation_threshold = _median(iti) * hesitation_multiplier if len(iti) else float("inf")
    hesitation_mask = iti > hesitation_threshold
    return {
        "tap_count": int(len(amplitudes)),
        "tap_frequency": float(len(amplitudes) / duration),
        "mean_amplitude": mean_amplitude,
        "median_amplitude": _median(amplitudes),
        "minimum_amplitude": float(np.min(amplitudes)) if len(amplitudes) else 0.0,
        "maximum_amplitude": float(np.max(amplitudes)) if len(amplitudes) else 0.0,
        "amplitude_std": _std(amplitudes),
        "amplitude_cv": float(_std(amplitudes) / mean_amplitude) if mean_amplitude else 0.0,
        "mean_velocity": float(np.mean(np.abs(velocity))),
        "median_velocity": float(np.median(np.abs(velocity))),
        "peak_velocity": float(np.max(np.abs(velocity))),
        "velocity_std": float(np.std(np.abs(velocity))),
        "mean_acceleration": float(np.mean(np.abs(acceleration))),
        "peak_acceleration": float(np.max(np.abs(acceleration))),
        "rms_acceleration": float(np.sqrt(np.mean(acceleration**2))),
        "acceleration_std": float(np.std(np.abs(acceleration))),
        "amplitude_decrement_percent": float((early - late) / early * 100.0) if early else 0.0,
        "amplitude_slope": slope,
        "mean_iti": _mean(iti),
        "median_iti": _median(iti),
        "iti_std": _std(iti),
        "iti_cv": float(_std(iti) / _mean(iti)) if _mean(iti) else 0.0,
        "hesitation_count": int(np.sum(hesitation_mask)),
        "longest_pause": float(np.max(iti)) if len(iti) else 0.0,
        "hesitation_timestamps": detection.tap_times[1:][hesitation_mask].tolist(),
        "tap_amplitudes": amplitudes.tolist(),
        "tap_times": detection.tap_times.tolist(),
    }


def _mean(values: np.ndarray) -> float:
    return float(np.mean(values)) if len(values) else 0.0


def _median(values: np.ndarray) -> float:
    return float(np.median(values)) if len(values) else 0.0


def _std(values: np.ndarray) -> float:
    return float(np.std(values)) if len(values) else 0.0
