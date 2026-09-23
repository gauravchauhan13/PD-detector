"""Selectable low-pass filters for timestamped tapping signals."""

from __future__ import annotations

import numpy as np
from scipy.signal import butter, filtfilt, savgol_filter


def filter_signal(values: np.ndarray, method: str = "moving_average", *, window: int = 5, cutoff_hz: float = 5.0, sample_rate_hz: float = 30.0) -> np.ndarray:
    """Filter a one-dimensional signal while preserving its length."""

    signal = np.asarray(values, dtype=float)
    if signal.ndim != 1 or len(signal) < 3:
        raise ValueError("values must contain at least three one-dimensional samples")
    if method == "moving_average":
        if window < 1:
            raise ValueError("window must be positive")
        kernel = np.ones(min(window, len(signal)), dtype=float)
        kernel /= kernel.sum()
        padded = np.pad(signal, (len(kernel) // 2, len(kernel) - 1 - len(kernel) // 2), mode="edge")
        return np.convolve(padded, kernel, mode="valid")
    if method == "savgol":
        if window % 2 == 0 or window < 3:
            raise ValueError("Savitzky-Golay window must be an odd number >= 3")
        return savgol_filter(signal, min(window, len(signal) if len(signal) % 2 else len(signal) - 1), polyorder=2)
    if method == "butterworth":
        if sample_rate_hz <= 0 or not 0 < cutoff_hz < sample_rate_hz / 2:
            raise ValueError("cutoff_hz must be below the Nyquist frequency")
        numerator, denominator = butter(2, cutoff_hz / (sample_rate_hz / 2), btype="low")
        return filtfilt(numerator, denominator, signal)
    raise ValueError(f"unknown filter method: {method}")
