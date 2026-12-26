"""Stratified participant bootstrap of the mean split AUC, keeping fitted scores fixed."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from evaluation.flagship import OUT, ROOT, check_rows, checked, require
from training.phase0 import load, split


def bootstrap_mean_split(d, y, seed=42, n=1000):
    # Reuse each person's multiplicity across every occurrence in every test fold.
    rng = np.random.default_rng(seed)
    multiplicity = np.zeros((n, len(y)))
    for label in [0, 1]:
        idx = np.flatnonzero(y == label)
        multiplicity[:, idx] = rng.multinomial(
            len(idx), np.full(len(idx), 1 / len(idx)), size=n
        )
    scores = []
    for _, frame in d.groupby("fold"):
        p = frame[frame.truth == 1]
        c = frame[frame.truth == 0]
        diff = p.prediction.to_numpy()[:, None] - c.prediction.to_numpy()
        wins = (diff > 0) + 0.5 * (diff == 0)
        pos = multiplicity[:, p.row]
        neg = multiplicity[:, c.row]
        pairs = pos.sum(axis=1) * neg.sum(axis=1)
        weighted = ((pos @ wins) * neg).sum(axis=1)
        scores.append(
            np.divide(weighted, pairs, out=np.full(n, np.nan), where=pairs > 0)
        )
    estimates = np.vstack(scores)
    valid = np.isfinite(estimates).all(0)
    require(valid.sum() > 0, "No valid bootstrap iterates")
    mean = estimates[:, valid].mean(0)
    return dict(
        seed=seed,
        attempts=n,
        complete=int(sum(valid)),
        low=float(np.quantile(mean, 0.025)),
        high=float(np.quantile(mean, 0.975)),
    )


def main():
    runs = pd.read_csv(ROOT / "summary.csv")
    out = {}
    for name in ("sst", "dst"):
        _, y, g = load(name)
        require(len(g) == len(set(g)), "Requires one row per group")
        folds = split(name, g)
        for r in runs[runs.task == name].itertuples():
            meta = json.loads((Path("experiments") / r.id / "run.json").read_text())
            path = checked(
                Path("results/predictions") / (r.id + ".csv"), meta["predictions"]
            )
            d = pd.read_csv(path)
            check_rows(d, folds, y, g, False)
            out[r.id] = bootstrap_mean_split(d, y)
    OUT.mkdir(exist_ok=True, parents=True)
    (OUT / "split_intervals.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
