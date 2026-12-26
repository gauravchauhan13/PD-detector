from dataclasses import replace

import pytest

from inference.research_fusion import Branch, encode, outside_support, simulate


def test_simulation_only():
    a = Branch(
        "tapping", "p", "v", "synthetic-unit", 0.4, 0.8, (0.1,), 0.1, synthetic=True
    )
    b = replace(a, kind="drawing", score=0.6, sigma=0.2, quality=0.9)
    assert simulate(a, b)["prediction"] == 0.5
    assert simulate(a, b, "weighted", weights=(1, 3))["prediction"] == pytest.approx(
        0.55
    )
    assert simulate(a, b, "quality")["prediction"] > 0.5
    assert simulate(a, b, "uncertainty")["prediction"] == pytest.approx(0.44)
    assert simulate(a, b, "features", head=sum)["prediction"] == 0.2
    for patch in [
        dict(target="class"),
        dict(participant="q"),
        dict(visit="w"),
        dict(synthetic=False),
        dict(score=0.9),
        dict(sigma=0.4),
        dict(quality=0),
        dict(valid=False),
        dict(score=float("nan")),
    ]:
        assert simulate(a, replace(b, **patch))["prediction"] is None
    assert simulate(a, None)["prediction"] is None
    assert simulate(a, b, "features")["prediction"] is None
    assert simulate(a, replace(b, sigma=None), "uncertainty")["prediction"] is None


def test_encoding():
    z = encode({"a": 2, "b": 4}, ["b", "a"], [2, 1], [1, 2])
    assert z == (2, 0.5)
    assert outside_support(z, [(-1, 1), (-1, 1)])
    with pytest.raises(ValueError):
        encode({}, ["speed"], [0], [1])
