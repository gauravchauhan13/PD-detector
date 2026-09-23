"""Optional drawing-model loading and inference."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import pandas as pd


class ModelUnavailableError(RuntimeError):
    """Raised when a drawing model cannot be loaded or used."""


def load_drawing_model(path: Path) -> Any:
    """Load a caller-selected serialized model with a clear error boundary."""

    if not Path(path).is_file():
        raise ModelUnavailableError(f"drawing model does not exist: {path}")
    try:
        return joblib.load(path)
    except Exception as exc:
        raise ModelUnavailableError(f"drawing model could not be loaded: {exc}") from exc


def predict_drawing(model: Any, features: dict[str, float | int | str]) -> dict[str, Any]:
    """Return an experimental model output without clinical interpretation."""

    numeric = {key: value for key, value in features.items() if isinstance(value, (int, float))}
    if not numeric:
        raise ModelUnavailableError("no numeric drawing features were available for prediction")
    try:
        prediction = model.predict(pd.DataFrame([numeric]))
    except Exception as exc:
        raise ModelUnavailableError(f"drawing model could not process the feature schema: {exc}") from exc
    result: dict[str, Any] = {"prediction": prediction[0], "experimental": True}
    if hasattr(model, "predict_proba"):
        try:
            result["probabilities"] = model.predict_proba(pd.DataFrame([numeric]))[0].tolist()
        except Exception:
            pass
    return result
