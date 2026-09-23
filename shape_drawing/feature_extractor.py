"""Feature extraction for validated drawing trajectories."""

from __future__ import annotations

import numpy as np
import pandas as pd


REQUIRED_COLUMNS = ("x", "y", "timestamp")


def extract_drawing_features(trajectory: pd.DataFrame) -> dict[str, float | str | int]:
    """Return reproducible spatial, temporal, and sensor features.

    Coordinates are retained in source units. Timestamp differences are treated
    as seconds when their median interval is below one and as milliseconds when
    the interval is larger, matching the observed UCI integer timestamp format.
    Empty or invalid trajectories raise ``ValueError`` instead of producing a
    misleading feature row.
    """

    missing = [column for column in REQUIRED_COLUMNS if column not in trajectory]
    if missing:
        raise ValueError(f"trajectory is missing required columns: {missing}")
    frame = trajectory.loc[:, [column for column in trajectory.columns]].copy()
    frame = frame.sort_values("timestamp").dropna(subset=list(REQUIRED_COLUMNS))
    if len(frame) < 2:
        raise ValueError("at least two valid trajectory rows are required")

    x = frame["x"].to_numpy(dtype=float)
    y = frame["y"].to_numpy(dtype=float)
    raw_time = frame["timestamp"].to_numpy(dtype=float)
    delta_time = np.diff(raw_time)
    positive_delta = delta_time[delta_time > 0]
    if len(positive_delta) == 0:
        raise ValueError("trajectory timestamps must contain increasing values")
    time_scale = 1.0 if float(np.median(positive_delta)) < 1.0 else 1000.0
    time_seconds = (raw_time - raw_time[0]) / time_scale
    dt = np.diff(time_seconds)
    valid = dt > 0
    dx = np.diff(x)[valid]
    dy = np.diff(y)[valid]
    dt = dt[valid]
    distances = np.hypot(dx, dy)
    velocity = distances / dt if len(dt) else np.array([], dtype=float)
    acceleration = np.diff(velocity) / dt[1:] if len(velocity) > 1 else np.array([], dtype=float)

    features: dict[str, float | str | int] = {
        "sample_count": int(len(frame)),
        "duration_seconds": float(time_seconds[-1]),
        "path_length": float(distances.sum()),
        "x_range": float(np.ptp(x)),
        "y_range": float(np.ptp(y)),
        "mean_velocity": _mean(velocity),
        "velocity_std": _std(velocity),
        "mean_acceleration": _mean(acceleration),
        "acceleration_std": _std(acceleration),
        "pause_count": int(np.sum(velocity <= 1e-12)) if len(velocity) else 0,
        "timestamp_scale": "seconds" if time_scale == 1.0 else "milliseconds",
    }
    for column, prefix in (("pressure", "pressure"), ("grip_angle", "grip_angle")):
        if column in frame:
            values = pd.to_numeric(frame[column], errors="coerce").dropna().to_numpy(dtype=float)
            features[f"{prefix}_mean"] = _mean(values)
            features[f"{prefix}_std"] = _std(values)
            features[f"{prefix}_range"] = float(np.ptp(values)) if len(values) else 0.0
    return features


def _mean(values: np.ndarray) -> float:
    return float(np.mean(values)) if len(values) else 0.0


def _std(values: np.ndarray) -> float:
    return float(np.std(values)) if len(values) else 0.0
