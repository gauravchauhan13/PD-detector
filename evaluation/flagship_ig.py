"""Exact line integral through the SST hybrid logistic logit in feature space."""

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch

from evaluation.flagship import OUT, ROOT, checked, load, split
from training.spatial import extract


def main():
    torch.set_num_threads(4)
    rows = pd.read_csv(ROOT / "summary.csv")
    uid = rows.query("variant=='hybrid' and task=='sst'").id.item()
    meta = json.loads((Path("experiments") / uid / "run.json").read_text())
    modelpath = Path("models/research/checkpoints") / uid / "first.joblib"
    scaler, div, head = joblib.load(checked(modelpath, meta["checkpoint"]))
    x, _, g = load("sst")
    test = split("sst", g)[0]["test"]
    x = np.column_stack(
        [extract().mean((2, 3)).numpy(), x[["rss", "pressure"]].to_numpy()]
    )
    z = scaler.transform(x[test]) / div
    d = pd.read_csv(Path("results/predictions") / (uid + ".csv"))
    np.testing.assert_allclose(head.predict_proba(z)[:, 1], d[d.fold == 0].prediction)
    # The gradient of this affine logit is constant along the segment from zero.
    attr = z * head.coef_[0]
    score = head.decision_function(z)
    np.testing.assert_allclose(attr.sum(1) + head.intercept_[0], score, atol=1e-8)
    noisy = (z + np.random.default_rng(42).normal(0, 0.01, z.shape) / div) * head.coef_[
        0
    ]
    result = dict(
        id=uid,
        fold=0,
        n=len(z),
        target="positive logit",
        baseline="training mean embedding and descriptors",
        blocks={},
    )
    for key, idx in [
        ("frozen_image", slice(None, -2)),
        ("rss", [-2]),
        ("pressure", [-1]),
    ]:
        masked = z.copy()
        masked[:, idx] = 0
        value = attr[:, idx].sum(1)
        residual = np.max(abs(score - head.decision_function(masked) - value))
        assert residual < 1e-7
        result["blocks"][key] = dict(
            mean_absolute=float(abs(value).mean()),
            sign_stability=float(
                np.mean(np.sign(value) == np.sign(noisy[:, idx].sum(1)))
            ),
            max_occlusion_residual=float(residual),
        )
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "integrated_gradients.json").write_text(json.dumps(result, indent=2))
    print(result)


if __name__ == "__main__":
    main()
