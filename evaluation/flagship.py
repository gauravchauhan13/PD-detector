"""Audit Phase 0 without rewriting the original experiments. Trusted local models only."""

import json
import platform
import time
import zipfile
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import psutil
from sklearn import metrics as sk
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedShuffleSplit

from datasets.audit import source, task
from training.phase0 import cfg, digest, load, split

OUT = Path("results/flagship")
ROOT = Path("results/benchmarks/phase0")
SPATIAL = {"raster", "trajectory", "hybrid"}


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def checked(path, expected):
    require(digest(path) == expected, "Integrity failure: " + path.name)
    return path


def check_rows(d, folds, y, g, tap):
    expected = []
    for f in folds:
        tr, te = f["train"], f["test"]
        require(sorted(tr + te) == list(range(len(y))), "Nonpartition")
        require(set(g[tr]).isdisjoint(g[te]), "Group overlap")
        expected.extend((f["fold"], i) for i in te)
    require(list(zip(d.fold, d.row, strict=True)) == expected, "Fold mismatch")
    require(
        np.array_equal(y[d.row], d.truth) and np.array_equal(g[d.row], d.group),
        "Label or group mismatch",
    )
    require(len(set(d.row)) == len(y), "Incomplete records")
    for v in (d.prediction, d.stress):
        require(
            np.isfinite(v).all() and (tap or v.between(0, 1).all()), "Invalid score"
        )


def metrics(y, p, tap):
    if tap:
        rounded = np.clip(np.rint(p), 0, 4)
        return dict(
            mae=sk.mean_absolute_error(y, p),
            accuracy=sk.accuracy_score(y, rounded),
            qwk=sk.cohen_kappa_score(
                y, rounded, weights="quadratic", labels=list(range(5))
            ),
        )
    h = p >= 0.5
    precision, recall, _ = sk.precision_recall_curve(y, p)
    bins = np.clip(np.floor(p * 10), 0, 9)
    sensitivity = sk.recall_score(y, h)
    return dict(
        accuracy=sk.accuracy_score(y, h),
        balanced_accuracy=sk.balanced_accuracy_score(y, h),
        precision=sk.precision_score(y, h, zero_division=0),
        recall=sensitivity,
        sensitivity=sensitivity,
        specificity=sk.recall_score(y, h, pos_label=0),
        f1=sk.f1_score(y, h),
        roc_auc=sk.roc_auc_score(y, p),
        pr_auc=-np.trapezoid(precision, recall),
        average_precision=sk.average_precision_score(y, p),
        brier=sk.brier_score_loss(y, p),
        ece=sum(abs((y - p)[bins == k].sum()) for k in range(10)) / len(p),
    )


def interval(g, y, p, tap):
    rng = np.random.default_rng(cfg["seed"])
    if tap:
        bygroup = [np.where(g == k)[0] for k in np.unique(g)]
        errors = np.abs(y - p)
        totals = np.array([errors[i].sum() for i in bygroup])
        n = np.array(list(map(len, bygroup)))
        i = rng.integers(len(n), size=(cfg["bootstrap"], len(n)))
        values = totals[i].sum(1) / n[i].sum(1)
    else:
        a, b = p[y == 0], p[y == 1]
        values = []
        for _ in range(cfg["bootstrap"]):
            diff = rng.choice(a, len(a))[:, None] - rng.choice(b, len(b))
            values.append((diff < 0).mean() + 0.5 * (diff == 0).mean())
    return np.quantile(values, [0.025, 0.975])


def compare(a, b):
    require(a.keys() == b.keys(), "Metric missing")
    np.testing.assert_allclose(
        list(a.values()), [b[k] for k in a], atol=1e-10, rtol=1e-10
    )


def explanations(model, a, names):
    def shap(x):
        return model.booster_.predict(x, pred_contrib=True, num_threads=1)

    def predict(x):
        return model.booster_.predict(x, num_threads=1)

    vals = shap(a)
    residual = np.max(abs(vals.sum(1) - predict(a)))
    require(residual < 1e-6, "Attribution sum")
    weights = abs(vals[:, :-1])
    noisy = abs(shap(a + np.random.default_rng(42).normal(0, 0.01, a.shape))[:, :-1])
    ranks = np.argsort(weights, axis=1)

    def shift(which):
        changed = a.copy()
        changed[np.arange(len(a)), ranks[:, which]] = 0
        return abs(predict(a) - predict(changed)).mean()

    return dict(
        max_error=residual,
        top_retention=(np.argmax(weights, axis=1) == np.argmax(noisy, axis=1)).mean(),
        top_shift=shift(-1),
        bottom_shift=shift(0),
        mean_abs=dict(zip(names, weights.mean(0), strict=True)),
    )


def replay(row, ck, x, y, fold, d, embedding):
    tr, te = fold["train"], fold["test"]
    left, right, model = joblib.load(ck)
    if row.variant in SPATIAL:
        desc = x[["rss", "pressure"]].to_numpy()
        raw = {
            "trajectory": desc,
            "hybrid": np.column_stack([embedding, desc]),
            "raster": embedding,
        }[row.variant]
        np.testing.assert_allclose(left.mean_, raw[tr].mean(0), rtol=1e-5, atol=1e-6)
        a = left.transform(raw) / right
    else:
        a = x[left].to_numpy()
        if right is not None:
            np.testing.assert_allclose(right.mean_, a[tr].mean(0))
            a = right.transform(a)

    def predict(b):
        if row.task == "tap":
            return model.booster_.predict(b, num_threads=1)
        return model.predict_proba(b)[:, 1]

    out = predict(a[te])
    np.testing.assert_allclose(out, d[d.fold == 0].prediction, atol=1e-6)
    times = []
    for _ in range(40):
        start = time.perf_counter_ns()
        value = predict(a[te[:1]])
        times.append((time.perf_counter_ns() - start) / 1000)
        np.testing.assert_allclose(value, out[:1], atol=1e-6)
    if row.variant == "nested22":
        # This is a model diagnostic on all feature vectors, including training cases.
        (OUT / "tapping_shap.json").write_text(
            json.dumps(explanations(model, a, left), indent=2)
        )
    if row.variant == "hybrid":
        # Integrated gradients for a linear logit along the zero to observed path.
        part = a[te] * model.coef_[0]
        delta = model.decision_function(a[te]) - model.intercept_[0]
        np.testing.assert_allclose(part.sum(1), delta, atol=1e-8)
        (OUT / "hybrid_attribution.json").write_text(
            json.dumps(
                dict(
                    mean_absolute_raster_logit=abs(part[:, :-2].sum(1)).mean(),
                    mean_absolute_dynamic_logit=abs(part[:, -2:].sum(1)).mean(),
                    max_completeness_error=abs(part.sum(1) - delta).max(),
                ),
                indent=2,
            )
        )
    return dict(
        p50_us=np.median(times),
        p95_us=np.percentile(times, 95),
        process_rss_mib=psutil.Process().memory_info().rss / 2**20,
    )


def batch_check(x, y, g, folds, ref):
    with zipfile.ZipFile(source("uci395.zip")) as z:
        paths = sorted(
            n
            for n in z.namelist()
            if n.startswith(("hw_dataset/", "new_dataset/"))
            and n.endswith(".txt")
            and "readme" not in n
        )
    batch = np.array([paths[i].startswith("new_dataset/") for i in g])
    data = list(task(0))
    rate = np.array([(len(a) - 1) * 1000 / np.ptp(a[:, 5]) for _, _, a in data])
    raw = x[["rss", "pressure"]].to_numpy()
    runs = []
    for name, mask, seed in [
        ("exact", np.ones(len(y), dtype=bool), 42),
        ("repeat", np.ones(len(y), dtype=bool), 734),
        ("original_batch", ~batch, 734),
    ]:
        xx, yy = raw[mask], y[mask]
        cv = StratifiedShuffleSplit(n_splits=50, test_size=0.5, random_state=seed)
        scores = []
        changes = []
        for k, (tr, te) in enumerate(cv.split(xx, yy)):
            model = RandomForestClassifier(random_state=seed + k, **cfg["drawing"]).fit(
                xx[tr], yy[tr]
            )
            p = model.predict_proba(xx[te])[:, 1]
            if name == "exact":
                require(te.tolist() == folds[k]["test"], "Seed mismatch")
                np.testing.assert_allclose(p, ref[ref.fold == k].prediction)
            scores.append(sk.roc_auc_score(yy[te], p))
            perturbed = xx[te].copy()
            perturbed[:, 1] *= 0.9
            changes.append(np.mean(abs(model.predict_proba(perturbed)[:, 1] - p)))
        runs.append(
            dict(
                scope=name,
                seed=seed,
                n=len(yy),
                controls=int(sum(yy == 0)),
                mean_auc=np.mean(scores),
                min_auc=min(scores),
                max_auc=max(scores),
                mean_abs_change_pressure_minus10pct=np.mean(changes),
            )
        )
    return dict(
        batch_only_auc=sk.roc_auc_score(y, batch.astype(int)),
        sampling_rate_auc=sk.roc_auc_score(y, rate),
        added_batch_pd=int(sum(y[batch])),
        added_batch_controls=int(sum(y[batch] == 0)),
        runs=runs,
    )


def main():
    import torch

    from training.spatial import extract, raster

    OUT.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(42)
    table = pd.read_csv(ROOT / "summary.csv")
    registry = pd.read_csv("models/research/registry.csv")
    ids = registry[registry.included].set_index("id").checkpoint.to_dict()
    require(
        len(table) == len(ids) == 14 and set(ids) == set(table.id), "Expected 14 runs"
    )
    hashes = json.loads(Path("datasets/checksums.json").read_text())
    for name in hashes:
        source(name)
    audit = json.loads(Path("datasets/audit.json").read_text())
    summary = []
    info = dict(
        verification_code=digest(Path(__file__)),
        python=platform.python_version(),
        cpu=platform.processor(),
        psutil=psutil.__version__,
    )
    for name in ["tap", "sst", "dst"]:
        tap = name == "tap"
        x, y, g = load(name)
        folds = split(name, g)
        embedding = None
        if not tap:
            images = [raster(a).tobytes() for _, _, a in task(int(name == "dst"))]
            info[name + "_duplicate_rasters"] = len(images) - len(set(images))
        if name == "sst":
            start = time.perf_counter()
            embedding = extract().mean((2, 3)).numpy()
            info["encoder_seconds_75_including_setup"] = time.perf_counter() - start
        for row in table[table.task == name].itertuples():
            print(row.id, flush=True)
            uid = row.id
            meta = json.loads((Path("experiments") / uid / "run.json").read_text())
            require(
                meta["status"] == "completed"
                and meta["id"] == uid
                and meta["variant"] == row.variant
                and meta["task"] == name
                and meta["split"] == audit[name]
                and meta["config"] == cfg
                and meta["input_hashes"] == hashes
                and ids[uid] == meta["checkpoint"],
                "Metadata mismatch",
            )
            checked(
                Path(
                    "training/spatial.py"
                    if row.variant in SPATIAL
                    else "training/phase0.py"
                ),
                meta["code"],
            )
            ck = checked(
                Path("models/research/checkpoints") / uid / "first.joblib", ids[uid]
            )
            d = pd.read_csv(
                checked(
                    Path("results/predictions") / (uid + ".csv"), meta["predictions"]
                )
            )
            check_rows(d, folds, y, g, tap)
            averaged = d.groupby("row").mean().reindex(range(len(y)))
            p = averaged.prediction.to_numpy()
            report = json.loads(
                (Path("results/metrics/phase0") / (uid + ".json")).read_text()
            )
            clean = metrics(y, p, tap)
            compare(clean, report["per_record"])
            compare(clean, {k: getattr(row, k) for k in clean})
            compare(metrics(y, averaged.stress.to_numpy(), tap), report["masked"])
            lo, hi = interval(g, y, p, tap)
            np.testing.assert_allclose([lo, hi], [row.low, row.high], atol=1e-10)
            auc = None
            if not tap:
                avg = (
                    pd.DataFrame(
                        [
                            metrics(b.truth.to_numpy(), b.prediction.to_numpy(), False)
                            for _, b in d.groupby("fold")
                        ]
                    )
                    .mean()
                    .to_dict()
                )
                compare(avg, report["mean_split"])
                auc = avg["roc_auc"]
                np.testing.assert_allclose(auc, row.mean_split_auc)
            if name == "sst" and row.variant == "rss+pressure":
                info["sst"] = batch_check(x, y, g, folds, d)
            summary.append(
                dict(
                    id=uid,
                    n=len(y),
                    groups=len(set(g)),
                    folds=len(folds),
                    heldout_rows=len(d),
                    mean_split_auc=auc,
                    low=lo,
                    high=hi,
                    **clean,
                    **replay(row, ck, x, y, folds[0], d, embedding),
                )
            )
    pd.DataFrame(summary).to_csv(OUT / "recomputed.csv", index=False)
    (OUT / "audit.json").write_text(json.dumps(info, indent=2, allow_nan=False))
    print("Verified", len(summary))


if __name__ == "__main__":
    main()
