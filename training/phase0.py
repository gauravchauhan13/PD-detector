"""Reproduction from licensed feature/trajectory releases. Run as a module."""

import argparse, json, os, platform, sys, time, uuid
from datetime import datetime, timezone
from pathlib import Path
from importlib.metadata import version
import joblib
import numpy as np
import pandas as pd
from scipy.interpolate import UnivariateSpline
from scipy.signal import find_peaks
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import mean_absolute_error
from sklearn.preprocessing import StandardScaler
from datasets.audit import tap, task, check, PRIVATE, digest

CONFIG = Path("configs/phase0.json")
cfg = json.loads(CONFIG.read_text())


def polar(a):
    t = (a[:, 5] - a[0, 5]) / 1000
    if np.any(np.diff(t) <= 0):
        raise ValueError("nonmonotonic")

    def interp(x):
        return UnivariateSpline(t, x, k=4, s=1000)(np.linspace(0, t[-1], 1000))

    x, y = interp(a[:, 0]), interp(a[:, 1])
    x -= x[0]
    y -= y[0]
    r = np.hypot(x, y)
    angle = np.unwrap(np.arctan2(y[1:], x[1:]))
    radius = r[1:]
    fitted = np.polyval(np.polyfit(angle, radius, 1), angle)
    rss = np.sum((radius - fitted) ** 2)
    return dict(
        rss=rss,
        r2=1 - rss / np.sum((radius - radius.mean()) ** 2),
        pressure=len(find_peaks(a[:, 3])[0]) / t[-1],
    )


def load(name):
    if name == "tap":
        return tap()
    data = list(task(0 if name == "sst" else 1))
    return (
        pd.DataFrame([polar(a) for _, _, a in data]),
        np.array([y for _, y, _ in data]),
        np.array([i for i, _, _ in data]),
    )


def split(name, g):
    f = PRIVATE / (name + ".json")
    info = json.loads(Path("datasets/audit.json").read_text())[name]
    if digest(f) != info["manifest"]:
        raise ValueError("split changed")
    m = json.loads(f.read_text())
    if m["groups"] != g.tolist():
        raise ValueError("order changed")
    for fold in m["folds"]:
        check(fold["train"], fold["test"], g)
    return m["folds"]


def eliminate(x, y):
    from lightgbm import LGBMRegressor

    remain = np.arange(x.shape[1])
    while len(remain) > 22:
        model = LGBMRegressor(n_jobs=1, verbosity=-1, random_state=cfg["seed"]).fit(
            x[:, remain], y
        )
        remain = np.delete(remain, np.argsort(model.feature_importances_)[0])
    return remain


def fit_one(x, y, g, f, kind, variant, folder):
    from lightgbm import LGBMRegressor, record_evaluation

    tr, te, k = f["train"], f["test"], f["fold"]
    started = time.perf_counter()
    is_tap = kind == "tap"
    cols = list(x)
    a = x.to_numpy()
    scaler = None
    curve = {}
    if is_tap:
        if variant == "nested22":
            cols = list(x.columns[eliminate(a[tr], y[tr])])
        if variant == "timing":
            cols = [n for n in cols if n.startswith(("frequency_", "period"))]
        a = x[cols].to_numpy()
        scaler = StandardScaler().fit(a[tr])
        a = scaler.transform(a)
        model = LGBMRegressor(**cfg["tap"])
        model.fit(
            a[tr],
            y[tr],
            eval_set=[(a[tr], y[tr])],
            eval_metric="l1",
            callbacks=[record_evaluation(curve)],
        )
        predict = lambda b: model.booster_.predict(b, num_threads=1)
    else:
        cols = variant.split("+")
        a = x[cols].to_numpy()
        model = RandomForestClassifier(
            random_state=cfg["seed"] + k, **cfg["drawing"]
        ).fit(a[tr], y[tr])
        predict = lambda b: model.predict_proba(b)[:, 1]
    elapsed = time.perf_counter() - started
    start = time.perf_counter_ns()
    pred = predict(a[te])
    us = (time.perf_counter_ns() - start) / 1000 / len(te)
    train = predict(a[tr])
    # No refitting, tuning or early stopping against the outer fold.
    loss = mean_absolute_error if is_tap else lambda y, p: float(np.mean((y - p) ** 2))
    trainloss = loss(y[tr], train)
    testloss = loss(y[te], pred)
    if k == 0:
        joblib.dump((cols, scaler, model), folder / "first.joblib", compress=3)
        c, s, m = joblib.load(folder / "first.joblib")
        b = x[c].to_numpy()[te]
        after = (
            m.booster_.predict(s.transform(b), num_threads=1)
            if is_tap
            else m.predict_proba(b)[:, 1]
        )
        np.testing.assert_allclose(after, pred)
        if curve:
            pd.DataFrame(next(iter(curve.values()))).to_csv(folder / "learning.csv", index=False)
    # Robustness test removes one prespecified channel using training medians
    b = a[te].copy()
    for i, n in enumerate(cols):
        if (is_tap and n.startswith("amplitude")) or n == "pressure":
            b[:, i] = np.median(a[tr, i])
    stress = predict(b)
    result = pd.DataFrame(
        dict(row=te, group=g[te], fold=k, truth=y[te], prediction=pred, stress=stress)
    )
    values = dict(
        fold=k,
        fit_seconds=elapsed,
        us_per_row=us,
        train_loss=trainloss,
        outer_loss=testloss,
    )
    importance = dict(
        zip(cols, model.feature_importances_ / max(1, model.feature_importances_.sum()))
    )
    return result, values, importance


def run(kind, variant, workers):
    now = datetime.now(timezone.utc)
    uid = (
        now.strftime("%Y%m%dT%H%M%S")
        + "-"
        + kind
        + "-"
        + variant
        + "-"
        + uuid.uuid4().hex[:6]
    )
    folder = Path("experiments") / uid
    folder.mkdir(parents=True)
    checkpoint = Path("models/research/checkpoints") / uid
    checkpoint.mkdir(parents=True)
    print(uid, flush=True)
    info = dict(
        id=uid,
        status="running",
        task=kind,
        variant=variant,
        config=cfg,
        workers=workers,
        python=sys.version,
        platform=platform.platform(),
        cpu=platform.processor(),
        threads=os.cpu_count(),
        device="CPU",
        versions={
            p: version(p)
            for p in ["numpy", "scipy", "pandas", "scikit-learn", "joblib", "lightgbm"]
        },
        input_hashes=json.loads(Path("datasets/checksums.json").read_text()),
        split=json.loads(Path("datasets/audit.json").read_text())[kind],
        code=digest(Path(__file__)),
    )
    meta = folder / "run.json"
    meta.write_text(json.dumps(info, indent=2))
    start = time.monotonic()
    try:
        x, y, g = load(kind)
        folds = split(kind, g)
        with joblib.parallel_config(backend="loky", inner_max_num_threads=1):
            runs = joblib.Parallel(n_jobs=workers, verbose=5)(
                joblib.delayed(fit_one)(x, y, g, f, kind, variant, checkpoint)
                for f in folds
            )
        preds, stats, importance = zip(*runs)
        out = Path("results/predictions")
        out.mkdir(exist_ok=True, parents=True)
        file = out / (uid + ".csv")
        pd.concat(preds).to_csv(file, index=False)
        pd.DataFrame(stats).to_csv(folder / "folds.csv", index=False)
        pd.DataFrame(importance).fillna(0).mean().sort_values(ascending=False).to_csv(
            folder / "importance.csv", header=["weight"]
        )
        if (checkpoint / "learning.csv").exists():
            (checkpoint / "learning.csv").replace(folder / "learning.csv")
        info.update(
            status="completed",
            predictions=digest(file),
            checkpoint=digest(checkpoint / "first.joblib"),
            bytes=(checkpoint / "first.joblib").stat().st_size,
        )
    except Exception as e:
        info.update(status="failed", reason=type(e).__name__ + ": " + str(e)[:160])
        raise
    finally:
        info["seconds"] = time.monotonic() - start
        meta.write_text(json.dumps(info, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("task", choices=["tap", "sst", "dst"])
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--variant", default=None)
    args = parser.parse_args()
    variants = (
        ["nested22"]
        if args.task == "tap"
        else ["rss+pressure", "rss", "r2", "pressure"]
    )
    for v in [args.variant] if args.variant else variants:
        run(args.task, v, args.workers)

