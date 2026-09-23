"""Timestamp-aware smoothing and numerical derivatives."""

from __future__ import annotations

import numpy as np


def smooth_signal(values: np.ndarray, window: int = 5) -> np.ndarray:
    """Apply a centered moving average while preserving signal length."""

    signal = np.asarray(values, dtype=float)
    if signal.ndim != 1 or len(signal) == 0:
        raise ValueError("values must be a non-empty one-dimensional signal")
    if window < 1:
        raise ValueError("window must be positive")
    if window == 1 or len(signal) == 1:
        return signal.copy()
    window = min(window, len(signal))
    kernel = np.ones(window, dtype=float) / window
    padded = np.pad(signal, (window // 2, window - 1 - window // 2), mode="edge")
    return np.convolve(padded, kernel, mode="valid")


def derivative(timestamps: np.ndarray, values: np.ndarray) -> np.ndarray:
    """Calculate a derivative using actual timestamps and finite differences."""

    time = np.asarray(timestamps, dtype=float)
    signal = np.asarray(values, dtype=float)
    if time.ndim != 1 or signal.ndim != 1 or len(time) != len(signal):
        raise ValueError("timestamps and values must be equal-length one-dimensional arrays")
    if len(time) < 2:
        return np.zeros_like(signal)
    delta = np.diff(time)
    if np.any(delta <= 0):
        raise ValueError("timestamps must be strictly increasing")
    return np.gradient(signal, time)
