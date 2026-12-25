"""Build public attribution illustrations exclusively from procedural inputs."""

import base64
import json
from pathlib import Path

import cv2
import joblib
import numpy as np
import pandas as pd
import torch
from xgboost import DMatrix

from evaluation.registry import verify
from inference.drawing import DRAW_MODEL, predict
from training.compare import digest


def build():
    out = Path("dashboard/static/bench")
    tab = Path("runs/tapping/XGBoost.joblib")
    meta = json.loads((tab.parent / "metrics.json").read_text())
    verify(tab, meta["results"]["XGBoost"]["artifact"])
    features = Path("data/processed/hubu_features.csv")
    verify(features, meta["sha256"])
    columns = list(pd.read_csv(features, nrows=0).filter(regex="^ml_"))
    model, _ = joblib.load(tab)
    rows = []
    for hz in [1, 2, 3]:
        row = [
            10,
            9 / hz,
            hz,
            1 / hz,
            1 / hz,
            1 / hz,
            0,
            1,
            1,
            1,
            0,
            0,
            0,
            0,
            1 / hz,
            0,
            0,
        ]
        if len(row) != len(columns):
            raise ValueError("Review input schema")
        d = DMatrix(np.array([row]))
        booster = model.get_booster()
        v = booster.predict(d, pred_contribs=True)[0]
        np.testing.assert_allclose(
            v.sum(), booster.predict(d, output_margin=True)[0], atol=1e-5
        )
        rows.append(
            dict(hz=hz, base=float(v[-1]), effects=dict(zip(columns, v[:-1].tolist())))
        )
    torch.set_num_threads(2)
    a = np.linspace(0, 6 * np.pi, 600)
    radius = np.linspace(0, 165, len(a))
    xy = np.stack([np.cos(a), np.sin(a)], axis=1) * radius[:, None] + 190
    image = np.full((380, 380, 3), 255, np.uint8)
    cv2.polylines(image, [xy.astype(np.int32)], False, (25, 25, 25), 3, cv2.LINE_AA)
    png = cv2.imencode(".png", image)[1].tobytes()
    result = predict(png)
    if not result:
        raise FileNotFoundError(DRAW_MODEL)
    (out / "spiral.png").write_bytes(png)
    for name in ["processed", "gradcam"]:
        (out / (name + ".png")).write_bytes(base64.b64decode(result[name]))
    (out / "examples.json").write_text(
        json.dumps(dict(rows=rows, cnn=digest(DRAW_MODEL), xgb=digest(tab)), indent=2)
    )


if __name__ == "__main__":
    build()
