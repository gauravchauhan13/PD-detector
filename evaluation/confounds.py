"""UCI steady spiral acquisition probes. All public outputs are aggregates."""

import hashlib
import json
import platform
import time
import zipfile
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw
from scipy.spatial.distance import pdist
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.model_selection import RepeatedStratifiedKFold
from threadpoolctl import threadpool_limits

from datasets.audit import digest, source, task
from training.phase0 import cfg, polar

OUT = Path("results/confounds")
SEED = 318
REPEATS = 5


def uniform_xy(xy):
    """Remove absolute position, size, acquisition density and elapsed time."""
    span = np.ptp(xy, axis=0).max()
    if not np.isfinite(xy).all() or span <= 0:
        raise ValueError("Degenerate")
    z = (xy - (xy.max(0) + xy.min(0)) / 2) / span
    arc = np.r_[0, np.cumsum(np.linalg.norm(np.diff(z, axis=0), axis=1))]
    valid = np.r_[True, np.diff(arc) > 0]
    return np.column_stack(
        [np.interp(np.linspace(0, arc[-1], 1000), arc[valid], v[valid]) for v in z.T]
    )


def geometry(z):
    x, y = (z - z[0]).T[:, 1:]
    theta = np.unwrap(np.arctan2(y, x))
    radius = np.hypot(x, y)
    fit = np.polyval(np.polyfit(theta, radius, 1), theta)
    return np.sum((fit - radius) ** 2)


def bitmap(z, width=2, resolution=224):
    img = Image.new("L", (resolution, resolution), 255)
    pts = [tuple(p) for p in z * (resolution * 200 / 224) + resolution / 2]
    ImageDraw.Draw(img).line(pts, fill=0, width=width)
    return np.asarray(img) < 128


def folds(y, g, batch):
    if len(set(g)) != len(y):
        raise ValueError("Repeated participant")
    strata = 2 * batch + y
    if min(np.unique(strata, return_counts=True)[1]) < 5:
        raise ValueError("Sparse strata")
    cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=REPEATS, random_state=SEED)
    for tr, te in cv.split(g, strata):
        if not set(g[tr]).isdisjoint(g[te]):
            raise ValueError("Group overlap")
        yield tr, te


def describe(y, p):
    return [
        roc_auc_score(y, p),
        balanced_accuracy_score(y, p >= 0.5),
        np.mean((p - y) ** 2),
    ]


def measure(scope, y, g, batch, arms):
    partitions = list(folds(y, g, batch))
    rows = []
    attribution = {}
    for name, features in arms.items():
        scores = []
        changes = []
        for k, (tr, te) in enumerate(partitions):
            model = RandomForestClassifier(random_state=SEED + k, **cfg["drawing"]).fit(
                features[tr], y[tr]
            )
            data = features[te]
            p = model.predict_proba(data)[:, 1]
            scores.append(describe(y[te], p))
            if name == "source":
                # Preserve the acquisition batch when permuting a column.
                rng = np.random.default_rng(SEED + k)
                idx = np.arange(len(te))
                for b in np.unique(batch[te]):
                    mask = batch[te] == b
                    idx[mask] = rng.permutation(idx[mask])
                shifted = []
                for j in range(2):
                    z = data.copy()
                    z[:, j] = data[idx, j]
                    shifted.append(
                        np.mean((model.predict_proba(z)[:, 1] - y[te]) ** 2)
                        - scores[-1][-1]
                    )
                changes.append(shifted)
        auc, ba, brier = np.mean(scores, axis=0)
        repeat = np.array(scores)[:, 0].reshape(REPEATS, 5).mean(1)
        rows.append(
            dict(
                scope=scope,
                arm=name,
                n=len(y),
                controls=sum(y == 0),
                mean_auc=auc,
                min_repeat_auc=min(repeat),
                max_repeat_auc=max(repeat),
                balanced_accuracy=ba,
                brier=brier,
            )
        )
        if changes:
            attribution = dict(
                zip(["rss", "pressure"], np.mean(changes, axis=0), strict=True)
            )
    return rows, attribution


def main():
    start = time.perf_counter()
    OUT.mkdir(parents=True, exist_ok=True)
    file = source("uci395.zip")
    with zipfile.ZipFile(file) as z:
        paths = sorted(
            n
            for n in z.namelist()
            if n.startswith(("hw_dataset/", "new_dataset/"))
            and n.endswith(".txt")
            and "readme" not in n
        )
    inputs = list(task(0))
    g = np.array([i for i, _, _ in inputs])
    y = np.array([label for _, label, _ in inputs])
    batch = np.array([int(paths[i].startswith("new_dataset/")) for i in g])
    if np.any(y[batch == 1] != 1):
        raise ValueError("Revisit batch comparison")
    a = [trace for _, _, trace in inputs]
    raw = pd.DataFrame([polar(t) for t in a])[["rss", "pressure"]].to_numpy()
    curves = np.stack([uniform_xy(t[:, :2]) for t in a])
    normalized = np.array([geometry(c) for c in curves])[:, None]
    source_metadata = np.array(
        [
            [
                len(t),
                np.ptp(t[:, 5]),
                (len(t) - 1) / np.ptp(t[:, 5]),
                np.ptp(t[:, :2], axis=0).max(),
            ]
            for t in a
        ]
    )
    images = np.array([bitmap(c) for c in curves])
    distance = pdist(images.reshape(len(y), -1).astype(float), "jaccard")
    rms = pdist(curves.reshape(len(y), -1)) / np.sqrt(curves.shape[1]) * 200

    def pixels(im):
        return im.reshape(len(y), 32, 7, 32, 7).mean(axis=(2, 4)).reshape(len(y), -1)

    arms = dict(
        source=raw,
        batch=batch[:, None],
        acquisition_proxies=source_metadata,
        pressure=raw[:, 1:],
        timestamped_rss=raw[:, :1],
        unit_arc_rss=normalized,
        ink=pixels(images),
        ink_thick=pixels(np.array([bitmap(c, 4) for c in curves])),
        ink_low_resolution=np.stack([bitmap(c, 1, 32).ravel() for c in curves]),
        blank=pixels(np.zeros_like(images)),
    )
    scopes = {"all": np.ones(len(y), dtype=bool), "original": batch == 0}
    rows = []
    attrib = {}
    for scope, mask in scopes.items():
        print("Running", scope, flush=True)
        section = {
            k: v[mask]
            for k, v in arms.items()
            if scope == "all"
            or k in ["source", "acquisition_proxies", "unit_arc_rss", "ink"]
        }
        scores, attrib[scope] = measure(scope, y[mask], g[mask], batch[mask], section)
        rows.extend(scores)
    mask = y == 1
    scores, _ = measure(
        "batch_among_PD",
        batch[mask],
        g[mask],
        np.zeros(sum(mask), dtype=int),
        {
            k: v[mask]
            for k, v in arms.items()
            if k in ["acquisition_proxies", "source", "unit_arc_rss", "ink"]
        },
    )
    rows.extend(scores)
    for record in scores:
        record["controls"] = None
    # Complementary class-specific test only. The newer batch has no controls.
    transfer = {}
    for key in ("source", "unit_arc_rss", "ink"):
        x = arms[key]
        model = RandomForestClassifier(random_state=SEED, **cfg["drawing"]).fit(
            x[batch == 0], y[batch == 0]
        )
        transfer[key] = float(np.mean(model.predict_proba(x[batch == 1])[:, 1] >= 0.5))
    manifest = hashlib.sha256(
        json.dumps([te.tolist() for _, te in folds(y, g, batch)]).encode()
    ).hexdigest()
    result = dict(
        code=digest(Path(__file__)),
        data=digest(file),
        split_hash=manifest,
        seed=SEED,
        repeats=REPEATS,
        folds=5,
        model=cfg["drawing"],
        python=platform.python_version(),
        packages={
            k: version(k)
            for k in ["scikit-learn", "numpy", "scipy", "pandas", "pillow"]
        },
        n=len(y),
        new_pd=int(sum(batch)),
        controls=int(sum(y == 0)),
        raw_xy_duplicates=len(y) - len({t[:, :2].tobytes() for t in a}),
        identical_rasters=int(sum(distance == 0)),
        max_iou=float(1 - min(distance)),
        min_rms_px=float(min(rms)),
        near_pairs=int(sum((distance <= 0.1) | (rms <= 1))),
        permutation_brier_increase=attrib,
        added_batch_sensitivity=transfer,
        elapsed_seconds=time.perf_counter() - start,
    )
    pd.DataFrame(rows).to_csv(OUT / "controls.csv", index=False)
    (OUT / "audit.json").write_text(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
