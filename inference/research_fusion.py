"""Offline algorithms for contract tests only. No clinical route imports this module."""

from dataclasses import dataclass
from math import exp, isfinite


@dataclass(frozen=True)
class Branch:
    kind: str
    participant: str
    visit: str
    target: str
    score: float
    quality: float
    embedding: tuple[float, ...]
    sigma: float | None = None
    valid: bool = True
    synthetic: bool = False


def encode(values, columns, center, scale):
    """Ordered, training-standardized features. Missing channels cannot be imputed."""
    if not columns or len(set(columns)) != len(columns):
        raise ValueError("columns")
    output = []
    for k, m, s in zip(columns, center, scale, strict=True):
        if k not in values or not all(map(isfinite, [values[k], m, s])) or s <= 0:
            raise ValueError("feature")
        output.append((values[k] - m) / s)
    return tuple(output)


def outside_support(vector, limits):
    """Univariate support check only. Bounds must come from the training fold."""
    return (
        not vector
        or len(limits) != len(vector)
        or any(
            not isfinite(x) or not lo <= x <= hi for x, (lo, hi) in zip(vector, limits)
        )
    )


def simulate(
    left,
    right,
    method="mean",
    *,
    weights=(1.0, 1.0),
    max_gap=0.3,
    max_sigma=0.25,
    min_quality=0.6,
    head=None,
):
    def abstain(reason):
        return dict(status="abstain", reason=reason, prediction=None)

    if left is None or right is None:
        return abstain("missing modality")
    if not left.synthetic or not right.synthetic:
        return abstain("unvalidated")
    if left.kind != "tapping" or right.kind != "drawing":
        return abstain("modality")
    for attr in ("participant", "visit", "target"):
        if not getattr(left, attr) or getattr(left, attr) != getattr(right, attr):
            return abstain(attr)
    if left.target != "synthetic-unit":
        return abstain("unsupported scale")
    for item in (left, right):
        if (
            not item.valid
            or not 0 <= item.score <= 1
            or not min_quality <= item.quality <= 1
            or not item.embedding
            or not all(map(isfinite, item.embedding))
        ):
            return abstain("invalid branch")
        if item.sigma is not None and not 0 < item.sigma <= max_sigma:
            return abstain("uncertain")
    if abs(left.score - right.score) > max_gap:
        return abstain("disagreement")
    z = left.embedding + right.embedding
    if method == "features":
        if head is None:
            return abstain("unavailable head")
        value = head(z)
        contributions = None
    else:
        if method == "mean":
            a, b = 1.0, 1.0
        elif method == "weighted":
            a, b = weights
        elif method == "quality":
            a, b = exp(left.quality), exp(right.quality)
        elif method == "uncertainty":
            if not left.sigma or not right.sigma:
                return abstain("unknown uncertainty")
            a, b = 1 / left.sigma**2, 1 / right.sigma**2
        else:
            raise ValueError("method")
        if min(a, b) < 0 or not isfinite(a + b) or a + b <= 0:
            return abstain("weights")
        contributions = [a / (a + b) * left.score, b / (a + b) * right.score]
        value = sum(contributions)
    if not 0 <= value <= 1:
        return abstain("invalid output")
    return dict(
        status="simulation", prediction=value, contributions=contributions, embedding=z
    )
