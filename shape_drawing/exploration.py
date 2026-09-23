"""Dataset-level exploratory summaries for validated drawing rows."""

from __future__ import annotations

from typing import Any

import pandas as pd


def summarize_drawing_dataset(frame: pd.DataFrame) -> dict[str, Any]:
    """Summarize participants, labels, tests, lengths, and missing sensor data."""

    required = {"x", "y", "timestamp"}
    missing = sorted(required.difference(frame.columns))
    if missing:
        raise ValueError(f"dataset is missing required columns: {missing}")
    summary: dict[str, Any] = {
        "row_count": int(len(frame)),
        "participant_count": int(frame["participant_id"].nunique()) if "participant_id" in frame else None,
        "test_count": int(frame["test_id"].nunique()) if "test_id" in frame else None,
        "diagnosis_counts": {str(key): int(value) for key, value in frame["diagnosis"].value_counts(dropna=False).items()} if "diagnosis" in frame else {},
        "missing_values": {str(key): int(value) for key, value in frame.isna().sum().items()},
        "sequence_lengths": {},
    }
    group_columns = [column for column in ("participant_id", "test_id") if column in frame]
    if group_columns:
        lengths = frame.groupby(group_columns, dropna=False).size()
        summary["sequence_lengths"] = {
            "minimum": int(lengths.min()),
            "median": float(lengths.median()),
            "maximum": int(lengths.max()),
        }
    if "timestamp" in frame:
        intervals = pd.to_numeric(frame["timestamp"], errors="coerce").diff().dropna()
        summary["timestamp_interval"] = {
            "minimum": float(intervals.min()) if len(intervals) else None,
            "median": float(intervals.median()) if len(intervals) else None,
            "maximum": float(intervals.max()) if len(intervals) else None,
        }
    return summary
