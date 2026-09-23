from pathlib import Path

import pandas as pd
import pytest

from shape_drawing.dataset import UCIParseError, load_uci_directory, read_uci_file


def _write_uci(path: Path, rows: str) -> Path:
    path.write_text(rows, encoding="utf-8")
    return path


def test_read_uci_file_parses_and_labels_rows(tmp_path: Path) -> None:
    path = _write_uci(
        tmp_path / "C_0001.txt",
        "200;204;0;73;910;1732647300;0\n201;205;0;80;900;1732647307;0\n",
    )

    frame = read_uci_file(path, diagnosis=0)

    assert list(frame.columns) == [
        "x", "y", "z", "pressure", "grip_angle", "timestamp",
        "test_id", "participant_id", "diagnosis", "source_file",
    ]
    assert frame.shape[0] == 2
    assert frame["participant_id"].unique().tolist() == ["C_0001"]
    assert frame["diagnosis"].unique().tolist() == [0]


def test_read_uci_file_drops_rows_missing_required_values(tmp_path: Path) -> None:
    path = _write_uci(
        tmp_path / "P_0001.txt",
        "200;204;0;73;910;1732647300;0\n"
        ";205;0;80;900;1732647307;0\n"
        "201;205;0;80;900;bad;0\n",
    )

    frame = read_uci_file(path, diagnosis=1)

    assert len(frame) == 1
    assert frame.iloc[0]["diagnosis"] == 1


def test_read_uci_file_rejects_wrong_shape(tmp_path: Path) -> None:
    path = _write_uci(tmp_path / "bad.txt", "1;2;3\n")

    with pytest.raises(UCIParseError, match="expected 7 columns"):
        read_uci_file(path, diagnosis=0)


def test_load_uci_directory_reports_failed_files(tmp_path: Path) -> None:
    control = _write_uci(tmp_path / "control.txt", "1;2;3;4;5;6;0\n")
    broken = _write_uci(tmp_path / "broken.txt", "1;2\n")

    frame, failed = load_uci_directory(
        tmp_path,
        control_files=[control, broken],
        parkinson_files=[],
    )

    assert len(frame) == 1
    assert failed == [broken]
    assert pd.api.types.is_numeric_dtype(frame["timestamp"])
