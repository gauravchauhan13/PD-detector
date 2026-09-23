import pandas as pd
from sklearn.dummy import DummyClassifier

from shape_drawing.predictor import predict_drawing


def test_predictor_marks_output_experimental() -> None:
    model = DummyClassifier(strategy="most_frequent").fit(pd.DataFrame({"path_length": [1, 2]}), [0, 1])

    result = predict_drawing(model, {"path_length": 1.5, "timestamp_scale": "milliseconds"})

    assert result["experimental"] is True
    assert result["prediction"] == 0
    assert "probabilities" in result
