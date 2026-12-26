from pathlib import Path
import json
import numpy as np
import pandas as pd
import pytest
from datasets.audit import check, task
from training.phase0 import polar, load, split, digest
from evaluation.phase0 import score, samples


def test_hand_pair_cannot_cross():
    with pytest.raises(ValueError):
        check([0, 1], [2], np.array([1, 2, 1]))


def test_spline_rejects_clock_reversal():
    with pytest.raises(ValueError):
        polar(np.zeros((10, 7)))


def test_metrics():
    truth = np.array([0, 0, 1, 1])
    r = score(truth, np.array([0, 0.25, 0.75, 1]), False)
    assert r["ece"] == pytest.approx(0.125)
    assert r["roc_auc"] == 1 and r["brier"] == pytest.approx(0.03125)
    assert score(np.arange(5), np.arange(5), True)["qwk"] == 1


def test_cluster_resampling():
    for rows in samples(np.array([0, 0, 1]), np.array([1, 2, 3]), True):
        assert (rows == 0).sum() == (rows == 1).sum()


@pytest.mark.skipif(
    not Path("datasets/private/uci395.zip").exists(), reason="requires acquired data"
)
def test_trajectory_removals():
    for code, n in enumerate([75, 70]):
        data = list(task(code))
        assert len(data) == len({a[:, :2].tobytes() for _, _, a in data}) == n
        assert all(np.all(np.diff(a[:, 5]) > 0) for _, _, a in data)


@pytest.mark.skipif(
    not Path("results/predictions").exists(), reason="requires offline training"
)
def test_research_evidence():
    summary = pd.read_csv("results/benchmarks/phase0/summary.csv")
    assert len(summary) == 14
    for name, rows in summary.groupby("task"):
        _, y, g = load(name)
        folds = split(name, g)
        for uid in rows.id:
            r = Path("experiments") / uid
            m = json.loads((r / "run.json").read_text())
            assert m["status"] == "completed"
            pred = Path("results/predictions") / (uid + ".csv")
            assert m["predictions"] == digest(pred)
            p = pd.read_csv(pred)
            assert list(zip(p.fold, p.row)) == [
                (f["fold"], i) for f in folds for i in f["test"]
            ]
            assert np.array_equal(y[p.row], p.truth)
            assert np.array_equal(g[p.row], p.group)
            ck = Path("models/research/checkpoints") / uid
            assert digest(ck / "first.joblib") == m["checkpoint"]
            assert (
                json.loads((ck / "meta.json").read_text())["availability"]
                == "experimental offline only"
            )
            assert len(pd.read_csv(r / "folds.csv")) == len(folds)
