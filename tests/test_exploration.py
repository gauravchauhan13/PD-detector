import pandas as pd

from shape_drawing.exploration import summarize_drawing_dataset


def test_dataset_summary_reports_groups_labels_and_missing_values() -> None:
    frame = pd.DataFrame(
        {
            "x": [1, 2, 3],
            "y": [2, 3, 4],
            "timestamp": [0, 1, 2],
            "participant_id": ["C1", "C1", "P1"],
            "test_id": [0, 0, 1],
            "diagnosis": [0, 0, 1],
            "pressure": [10, None, 12],
        }
    )

    summary = summarize_drawing_dataset(frame)

    assert summary["participant_count"] == 2
    assert summary["test_count"] == 2
    assert summary["diagnosis_counts"] == {"0": 2, "1": 1}
    assert summary["missing_values"]["pressure"] == 1
    assert summary["sequence_lengths"]["maximum"] == 2
