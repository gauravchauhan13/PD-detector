import numpy as np
import pandas as pd
import pytest

from shape_drawing.training import train_drawing_model


def test_training_splits_by_participant() -> None:
    participants = pd.Series([f"C{i}" for i in range(4)] + [f"P{i}" for i in range(4)])
    features = pd.DataFrame({"path_length": [1, 1.1, 1.2, 1.3, 4, 4.1, 4.2, 4.3]})
    labels = pd.Series([0, 0, 0, 0, 1, 1, 1, 1])

    _, evaluation = train_drawing_model(features, labels, participants, random_state=7)

    assert set(evaluation.train_participants).isdisjoint(evaluation.test_participants)
    assert evaluation.train_participants
    assert evaluation.test_participants
    assert 0.0 <= evaluation.macro_f1 <= 1.0


def test_training_rejects_single_class_data() -> None:
    features = pd.DataFrame({"path_length": np.arange(8, dtype=float)})
    labels = pd.Series([0] * 8)
    participants = pd.Series([f"P{i}" for i in range(8)])

    with pytest.raises(ValueError, match="both diagnosis classes"):
        train_drawing_model(features, labels, participants)
