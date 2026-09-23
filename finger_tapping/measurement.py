"""Typed hand-landmark representations and normalized distance measurement."""

from __future__ import annotations

from dataclasses import dataclass
from math import dist
from typing import Literal

Point3D = tuple[float, float, float]


@dataclass(frozen=True)
class LandmarkFrame:
    timestamp: float
    frame_number: int
    handedness: Literal["Left", "Right", "Unknown"]
    thumb_tip: Point3D
    index_tip: Point3D
    wrist: Point3D
    index_mcp: Point3D
    middle_mcp: Point3D
    landmarks: tuple[Point3D, ...] | None = None


def normalized_thumb_index_distance(frame: LandmarkFrame) -> tuple[float, float]:
    """Return ``(raw_distance, normalized_distance)`` in landmark units."""

    raw_distance = dist(frame.thumb_tip, frame.index_tip)
    hand_reference = dist(frame.wrist, frame.middle_mcp)
    if hand_reference <= 0:
        raise ValueError("hand reference distance must be positive")
    return raw_distance, raw_distance / hand_reference


def landmark_frame_to_record(
    frame: LandmarkFrame,
    *,
    raw_distance: float,
    normalized_distance: float,
    frame_width: int,
    frame_height: int,
) -> dict[str, float | int | str | bool]:
    """Flatten the required landmarks into one reproducible raw-signal row."""

    record: dict[str, float | int | str | bool] = {
        "timestamp": frame.timestamp,
        "frame_number": frame.frame_number,
        "frame_width": frame_width,
        "frame_height": frame_height,
        "handedness": frame.handedness,
        "raw_distance": raw_distance,
        "normalized_distance": normalized_distance,
        "tracking_valid": True,
    }
    for name, point in (
        ("thumb", frame.thumb_tip),
        ("index", frame.index_tip),
        ("wrist", frame.wrist),
        ("middle_mcp", frame.middle_mcp),
    ):
        for axis, value in zip(("x", "y", "z"), point):
            record[f"{name}_{axis}"] = value
    return record
