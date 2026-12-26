"""Software checks for offline scientific verification, no participant files needed."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from evaluation.flagship import check_rows, checked, interval, metrics


def test_integrity_rejects_corruption():
    bad = Path(__file__)

    with pytest.raises(ValueError, match="Integrity"):
        checked(bad, "0" * 64)


def test_mismatched_group_label_and_duplicate_partition():
    folds = [dict(fold=k, train=[1 - k], test=[k]) for k in range(2)]
    g = np.array([0, 1])
    d = pd.DataFrame(
        dict(fold=g, row=g, truth=g, group=g, prediction=[0.1, 0.8], stress=[0.2, 0.6])
    )
    check_rows(d, folds, g, g, False)
    with pytest.raises(ValueError, match="Group overlap"):
        check_rows(d, folds, g, g * 0, False)
    with pytest.raises(ValueError, match="Label"):
        check_rows(d, folds, 1 - g, g, False)
    with pytest.raises(ValueError, match="Invalid score"):
        check_rows(d.assign(stress=np.nan), folds, g, g, False)
    folds[0]["test"].append(0)
    with pytest.raises(ValueError, match="Nonpartition"):
        check_rows(d, folds, g, g, False)


def test_ties_and_calibration():
    y = np.array([0, 1, 0, 1])
    p = np.full(4, 0.5)
    a = metrics(y, p, False)
    assert a["roc_auc"] == 0.5 and a["brier"] == 0.25 and a["ece"] == 0
    assert a["specificity"] == 0 and a["sensitivity"] == 1
    np.testing.assert_allclose(interval(np.arange(4), y, p, False), [0.5, 0.5])
