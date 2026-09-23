"""UCI Spiral trajectory discovery, parsing, and validation."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

import pandas as pd

from config import UCI_COLUMNS


class UCIParseError(ValueError):
    """Raised when a UCI trajectory file cannot satisfy the expected schema."""


def discover_uci_files(directory: Path) -> list[Path]:
    """Return candidate UCI files below *directory* in deterministic order."""

    if not directory.exists():
        return []
    return sorted(
        path
        for path in directory.rglob("*")
        if path.is_file() and path.suffix.lower() not in {".zip", ".md"}
    )


def read_uci_file(path: Path, diagnosis: int) -> pd.DataFrame:
    """Read one semicolon-delimited UCI trajectory and attach its labels.

    The source format has seven headerless columns. Invalid numeric rows are
    discarded only when required coordinates or timestamps are missing; optional
    sensor columns remain nullable so their absence is visible to downstream code.
    """

    if diagnosis not in (0, 1):
        raise UCIParseError("diagnosis must be 0 (control) or 1 (Parkinson)")
    if not path.is_file():
        raise UCIParseError(f"UCI file does not exist: {path}")

    try:
        frame = pd.read_csv(path, sep=";", header=None)
    except (OSError, pd.errors.ParserError) as exc:
        raise UCIParseError(f"could not read UCI file {path}: {exc}") from exc

    frame = frame.dropna(axis=1, how="all")
    if frame.shape[1] != len(UCI_COLUMNS):
        raise UCIParseError(
            f"{path.name}: expected {len(UCI_COLUMNS)} columns, found {frame.shape[1]}"
        )

    frame.columns = UCI_COLUMNS
    for column in UCI_COLUMNS:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")

    frame = frame.dropna(subset=["x", "y", "timestamp"]).reset_index(drop=True)
    if frame.empty:
        raise UCIParseError(f"{path.name}: no valid coordinate/timestamp rows")

    frame["participant_id"] = path.stem
    frame["diagnosis"] = diagnosis
    frame["source_file"] = str(path)
    return frame


def load_uci_directory(
    directory: Path,
    control_files: Iterable[Path] | None = None,
    parkinson_files: Iterable[Path] | None = None,
) -> tuple[pd.DataFrame, list[Path]]:
    """Load labeled UCI files and return ``(data, failed_files)``.

    Explicit file lists preserve the notebook's class-directory workflow. When
    omitted, files are discovered below ``directory/control`` and
    ``directory/parkinson`` if those folders exist.
    """

    if control_files is None:
        control_files = _files_in_label_directory(directory, "control")
    if parkinson_files is None:
        parkinson_files = _files_in_label_directory(directory, "parkinson")

    frames: list[pd.DataFrame] = []
    failed: list[Path] = []
    for diagnosis, paths in ((0, control_files), (1, parkinson_files)):
        for path in paths:
            try:
                frames.append(read_uci_file(Path(path), diagnosis))
            except UCIParseError:
                failed.append(Path(path))

    if not frames:
        raise UCIParseError("no valid UCI files were loaded")
    return pd.concat(frames, ignore_index=True), failed


def _files_in_label_directory(directory: Path, label: str) -> list[Path]:
    label_directory = directory / label
    if label_directory.exists():
        return discover_uci_files(label_directory)
    return []
