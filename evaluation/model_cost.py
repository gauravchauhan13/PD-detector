"""Offline timings. Trusted local fold artifacts only."""

import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from training.phase0 import digest, load, split


def measure(row):
    name = row["task"]
    uid = row["id"]
    start = time.perf_counter()
    x, y, g = load(name)
    te = split(name, g)[0]["test"]
    prep = time.perf_counter() - start
    file = Path("models/research/checkpoints") / uid / "first.joblib"
    if digest(file) != row["sha256"]:
        raise ValueError("Checkpoint mismatch")
    t = time.perf_counter()
    cols, sc, model = joblib.load(file)
    elapsed = time.perf_counter() - t
    features = x[cols].to_numpy()[te]

    def run():
        if sc is not None:
            return model.booster_.predict(sc.transform(features), num_threads=1)
        return model.predict_proba(features)[:, 1]

    actual = []
    t = time.perf_counter()
    first = run()
    cold = time.perf_counter() - t
    saved = pd.read_csv(Path("results/predictions") / (uid + ".csv"))
    np.testing.assert_allclose(first, saved[saved.fold == 0].prediction)
    for _ in range(30):
        t = time.perf_counter()
        values = run()
        actual.append((time.perf_counter() - t) * 1000)
        np.testing.assert_array_equal(values, first)
    return dict(
        id=uid,
        artifact_bytes=file.stat().st_size,
        input_rows=len(y),
        batch_rows=len(te),
        dataset_load_validate_ms=1000 * prep,
        deserialize_ms=1000 * elapsed,
        first_batch_ms=1000 * cold,
        warm_batch_median_ms=np.median(actual),
        warm_batch_p95_ms=np.percentile(actual, 95),
        repeats=len(actual),
        identical=True,
    )


if __name__ == "__main__":
    items = json.loads(Path("dashboard/registry.json").read_bytes())
    rows = [measure(r) for r in items if r["variant"] in ("nested22", "rss+pressure")]
    Path("results/flagship/model_cost.json").write_text(json.dumps(rows, indent=2))
