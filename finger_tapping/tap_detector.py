"""Detection of thumb-index closing events from normalized distance."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.signal import find_peaks


@dataclass(frozen=True)
class TapDetection:
    tap_indices: np.ndarray
    tap_times: np.ndarray
    amplitudes: np.ndarray


def detect_taps(
    timestamps: np.ndarray,
    filtered_distance: np.ndarray,
    *,
    minimum_interval_seconds: float = 0.15,
    prominence: float | None = None,
) -> TapDetection:
    """Detect local distance minima and estimate each cycle's amplitude."""

    time = np.asarray(timestamps, dtype=float)
    distance = np.asarray(filtered_distance, dtype=float)
    if len(time) != len(distance) or len(time) < 3:
        raise ValueError("timestamps and signal need at least three equal-length samples")
    if np.any(np.diff(time) <= 0):
        raise ValueError("timestamps must be strictly increasing")
    if minimum_interval_seconds <= 0:
        raise ValueError("minimum_interval_seconds must be positive")

    candidate_indices, properties = find_peaks(
        -distance,
        prominence=prominence if prominence is not None else max(float(np.std(distance)) * 0.25, 1e-6),
    )
    selected: list[int] = []
    for index in candidate_indices:
        if not selected or time[index] - time[selected[-1]] >= minimum_interval_seconds:
            selected.append(int(index))
        elif distance[index] < distance[selected[-1]]:
            selected[-1] = int(index)

    tap_indices = np.asarray(selected, dtype=int)
    amplitudes = _cycle_amplitudes(distance, tap_indices)
    return TapDetection(tap_indices, time[tap_indices], amplitudes)


def _cycle_amplitudes(distance: np.ndarray, tap_indices: np.ndarray) -> np.ndarray:
    if len(tap_indices) == 0:
        return np.array([], dtype=float)
    amplitudes = []
    for position, index in enumerate(tap_indices):
        left = tap_indices[position - 1] if position else 0
        right = tap_indices[position + 1] if position + 1 < len(tap_indices) else len(distance) - 1
        surrounding = np.concatenate((distance[left:index], distance[index + 1 : right + 1]))
        amplitudes.append(float(np.max(surrounding) - distance[index]) if len(surrounding) else 0.0)
    return np.asarray(amplitudes, dtype=float)
