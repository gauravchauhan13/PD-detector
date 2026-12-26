"""Algorithmic fixtures only."""

import numpy as np
import pytest

from evaluation.confounds import bitmap, folds, geometry, uniform_xy


def test_arc_removes_scale_origin_and_duplicate_ticks():
    p = np.array([[1.0, 1.0], [2.0, 2.0], [3.0, 2.0], [3.0, 1.0]])
    z = uniform_xy(p)
    repeated = np.repeat(5 * p + 180, [3, 2, 7, 4], axis=0)
    np.testing.assert_allclose(z, uniform_xy(repeated))
    assert np.isfinite(geometry(z))
    assert bitmap(z).shape == (224, 224)
    assert bitmap(z, 4).sum() > bitmap(z, 2).sum()
    with pytest.raises(ValueError):
        uniform_xy(np.zeros((8, 2)))


def test_splits_stratify_batch_and_target():
    y = np.repeat([0, 1, 1], 10)
    g = np.arange(len(y))
    b = np.repeat([0, 0, 1], 10)
    for tr, te in folds(y, g, b):
        assert not set(g[tr]) & set(g[te])
        assert set(2 * b[te] + y[te]) == {0, 1, 3}
    with pytest.raises(ValueError):
        list(folds(y, g * 0, b))
