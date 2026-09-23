"""Participant-aware baseline training for drawing diagnosis labels."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


@dataclass(frozen=True)
class DrawingEvaluation:
    accuracy: float
    balanced_accuracy: float
    macro_f1: float
    train_participants: tuple[str, ...]
    test_participants: tuple[str, ...]


def train_drawing_model(
    features: pd.DataFrame,
    labels: pd.Series,
    participants: pd.Series,
    *,
    test_size: float = 0.25,
    random_state: int = 42,
) -> tuple[Pipeline, DrawingEvaluation]:
    """Train logistic regression after splitting whole participants."""

    if not (0 < test_size < 1):
        raise ValueError("test_size must be between 0 and 1")
    if not (len(features) == len(labels) == len(participants)):
        raise ValueError("features, labels, and participants must have equal lengths")
    if labels.nunique() < 2:
        raise ValueError("both diagnosis classes are required")
    if participants.nunique() < 4:
        raise ValueError("at least four participants are required for a baseline split")

    numeric_features = features.select_dtypes(include=[np.number]).replace([np.inf, -np.inf], np.nan).fillna(0.0)
    if numeric_features.shape[1] == 0:
        raise ValueError("at least one numeric feature is required")
    splitter = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=random_state)
    train_idx, test_idx = next(splitter.split(numeric_features, labels, groups=participants))
    train_labels = labels.iloc[train_idx]
    test_labels = labels.iloc[test_idx]
    if train_labels.nunique() < 2 or test_labels.nunique() < 2:
        raise ValueError("group split must contain both diagnosis classes in train and test")

    model = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("classifier", LogisticRegression(max_iter=1000, random_state=random_state)),
        ]
    )
    model.fit(numeric_features.iloc[train_idx], train_labels)
    predictions = model.predict(numeric_features.iloc[test_idx])
    evaluation = DrawingEvaluation(
        accuracy=float(accuracy_score(test_labels, predictions)),
        balanced_accuracy=float(balanced_accuracy_score(test_labels, predictions)),
        macro_f1=float(f1_score(test_labels, predictions, average="macro")),
        train_participants=tuple(sorted(participants.iloc[train_idx].astype(str).unique())),
        test_participants=tuple(sorted(participants.iloc[test_idx].astype(str).unique())),
    )
    return model, evaluation


def save_drawing_model(model: Pipeline, path: Path) -> None:
    """Serialize a trained model to a caller-selected artifact path."""

    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, path)
