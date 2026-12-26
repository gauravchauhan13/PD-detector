"""Regenerate aggregate Phase 0 evidence. No fitting or threshold tuning."""

from pathlib import Path
import json
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn import metrics as sk
from sklearn.calibration import calibration_curve
from training.phase0 import load, split, cfg, digest

out = Path("results")
fig = out / "figures" / "phase0"
bench = out / "benchmarks" / "phase0"
metrics = out / "metrics" / "phase0"


def score(y, p, tap):
    if tap:
        c = np.rint(p).clip(0, 4)
        return dict(
            mae=np.abs(y - p).mean(),
            qwk=sk.cohen_kappa_score(y, c, labels=list(range(5)), weights="quadratic"),
            accuracy=(c == y).mean(),
        )
    h = p >= 0.5
    tn, fp, fn, tp = np.bincount(2 * y + h, minlength=4)
    r = tp / (tp + fn)
    s = tn / (tn + fp)
    pr, re, _ = sk.precision_recall_curve(y, p)
    ece = np.abs(
        np.bincount(np.minimum((10 * p).astype(int), 9), weights=p - y)
    ).sum() / len(y)
    return dict(
        accuracy=(y == h).mean(),
        balanced_accuracy=(r + s) / 2,
        precision=tp / max(tp + fp, 1),
        recall=r,
        sensitivity=r,
        specificity=s,
        f1=2 * tp / (2 * tp + fn + fp),
        roc_auc=sk.roc_auc_score(y, p),
        pr_auc=sk.auc(re, pr),
        average_precision=sk.average_precision_score(y, p),
        brier=((p - y) ** 2).mean(),
        ece=ece,
    )


def samples(g, y, tap):
    rng = np.random.default_rng(cfg["seed"])
    groups = [np.flatnonzero(g == v) for v in np.unique(g)]
    byclass = [np.flatnonzero(y == v) for v in (0, 1)]
    for _ in range(cfg["bootstrap"]):
        if tap:
            yield np.concatenate(
                [groups[j] for j in rng.integers(len(groups), size=len(groups))]
            )
        else:
            yield np.concatenate([rng.choice(j, len(j)) for j in byclass])


def save(f, name):
    f.tight_layout()
    f.savefig(fig / (name + ".png"), dpi=145, bbox_inches="tight")
    plt.close(f)


def analyse(folder, meta, inputs, indices):
    name = meta["task"]
    tap = name == "tap"
    uid = meta["id"]
    x, y, g = inputs
    f = out / "predictions" / (uid + ".csv")
    chk = Path("models/research/checkpoints") / uid / "first.joblib"
    if digest(f) != meta["predictions"] or digest(chk) != meta["checkpoint"]:
        raise ValueError("Artifact hash mismatch")
    d = pd.read_csv(f)
    folds = split(name, g)
    expected = [(s["fold"], r) for s in folds for r in s["test"]]
    if (
        list(zip(d.fold, d.row)) != expected
        or not np.array_equal(d.truth, y[d.row])
        or not np.array_equal(d.group, g[d.row])
    ):
        raise ValueError("Predictions do not match held-out records")
    m = d.groupby("row").mean().reindex(range(len(y)))
    if not np.isfinite(m.to_numpy()).all():
        raise ValueError("Incomplete coverage")
    p = m.prediction.to_numpy()
    v = meta["variant"]
    key = "mae" if tap else "roc_auc"
    table = pd.read_csv(folder / "folds.csv")
    if not tap:
        by = pd.DataFrame(
            [
                score(a.truth.to_numpy(), a.prediction.to_numpy(), False)
                for _, a in d.groupby("fold")
            ]
        )
        by.to_csv(metrics / (uid + "-splits.csv"), index_label="fold")
    row = score(y, p, tap)
    masked = score(y, m.stress.to_numpy(), tap)
    boot = pd.DataFrame([score(y[i], p[i], tap) for i in indices])
    ci = boot.quantile([0.025, 0.975]).T
    details = dict(
        id=uid,
        per_record=row,
        masked=masked,
        ci95=ci.to_dict("index"),
        mean_split=None if tap else by.mean().to_dict(),
    )
    if not tap:
        keep = np.argsort(-abs(p - 0.5), kind="stable")[: int(np.ceil(0.9 * len(y)))]
        details["coverage90"] = dict(
            retained=len(keep),
            controls=int(sum(y[keep] == 0)),
            error=float(np.mean((p[keep] >= 0.5) != y[keep])),
        )
    if tap:
        details["group_mae"] = pd.Series(abs(y - p)).groupby(g).mean().mean()
        details["mae_by_rating"] = {str(i): abs(y - p)[y == i].mean() for i in range(5)}
    (metrics / (uid + ".json")).write_text(
        json.dumps(details, indent=2, allow_nan=False)
    )
    sidecar = dict(
        **meta,
        threshold=None if tap else 0.5,
        validation_metrics=details,
        availability="experimental offline only",
        artifact_file="first.joblib",
    )
    tmp = chk.with_suffix(".tmp")
    tmp.write_text(json.dumps(sidecar, indent=2, allow_nan=False))
    tmp.replace(chk.with_name("meta.json"))
    if v == "raster":
        f, a = plt.subplots(figsize=(5, 4))
        im = a.imshow(np.loadtxt(folder / "cam.csv", delimiter=","), cmap="inferno")
        a.set_title("Mean Grad-CAM | fold 0 held-out spirals")
        a.axis("off")
        f.colorbar(im, ax=a)
        save(f, "sst-cam")
    primary = v == ("nested22" if tap else "rss+pressure")
    if primary:
        f, axes = plt.subplots(1, 2 if tap else 4, figsize=(9 if tap else 15, 3.4))
        sk.ConfusionMatrixDisplay.from_predictions(
            y,
            np.rint(p).clip(0, 4) if tap else p >= 0.5,
            ax=axes[0],
            colorbar=False,
            cmap="Blues",
        )
        axes[0].set_title(name.upper() + " | held-out records")
        if tap:
            axes[1].hist(p - y, bins=25)
            axes[1].set(xlabel="Estimate minus rating", ylabel="Hands")
        else:
            sk.RocCurveDisplay.from_predictions(y, p, ax=axes[1], name=name)
            sk.PrecisionRecallDisplay.from_predictions(y, p, ax=axes[2], name=name)
            obs, est = calibration_curve(y, p, n_bins=10)
            axes[3].plot([0, 1], [0, 1], "--", color="gray")
            axes[3].plot(est, obs, "o-")
            axes[3].set(xlabel="Mean score", ylabel="Observed fraction")
        save(f, name + "-predictions")
        imp = pd.read_csv(folder / "importance.csv", index_col=0).weight.head(10)
        f, a = plt.subplots(1, 2, figsize=(10, 4))
        imp.sort_values().plot.barh(ax=a[0], color="#138578")
        a[0].set_xlabel("Mean normalized importance")
        col = imp.index[0]
        a[1].boxplot(
            [x.loc[y == i, col] for i in np.unique(y)], tick_labels=np.unique(y)
        )
        a[1].set(xlabel="Reference label", title=col)
        save(f, name + "-features")
    return (
        dict(
            id=uid,
            task=name,
            variant=v,
            primary_metric=key,
            **row,
            low=ci.loc[key, 0.025],
            high=ci.loc[key, 0.975],
            masked=masked[key],
            mean_split_auc=None if tap else by.roc_auc.mean(),
            median_us=table.us_per_row.median(),
            checkpoint_bytes=meta["bytes"],
            seconds=meta["seconds"],
        ),
        boot[key],
        table.outer_loss if tap else by.roc_auc,
    )


def main():
    for path in [fig, bench, metrics]:
        path.mkdir(parents=True, exist_ok=True)
    runs = {}
    for folder in sorted(Path("experiments").glob("*")):
        if not (folder / "run.json").exists():
            continue
        m = json.loads((folder / "run.json").read_text())
        if m.get("status") == "completed" and m.get("config") == cfg:
            runs[m["task"], m["variant"]] = (folder, m)
    rows = []
    changes = []
    for name in ["sst", "dst", "tap"]:
        tap = name == "tap"
        ref = "nested22" if tap else "rss+pressure"
        if (name, ref) not in runs:
            continue
        data = load(name)
        indices = list(samples(data[2], data[1], tap))
        dist = {}
        boots = {}
        current = []
        for (task, v), args in runs.items():
            if task != name:
                continue
            print(task, v, flush=True)
            row, boots[v], dist[v] = analyse(*args, data, indices)
            current.append(row)
        rows.extend(current)
        pairs = [(v, ref) for v in boots if v != ref]
        if "hybrid" in boots:
            pairs.extend([("hybrid", "raster"), ("hybrid", "trajectory")])
        for v, ref in pairs:
            diff = boots[v] - boots[ref]
            changes.append(
                dict(
                    task=name,
                    variant=v,
                    reference=ref,
                    metric=row["primary_metric"],
                    delta=next(
                        t[t["primary_metric"]] for t in current if t["variant"] == v
                    )
                    - next(
                        t[t["primary_metric"]] for t in current if t["variant"] == ref
                    ),
                    low=diff.quantile(0.025),
                    high=diff.quantile(0.975),
                )
            )
        f, a = plt.subplots(1, 2, figsize=(14, 4.5))
        pd.DataFrame(dist).boxplot(ax=a[0], rot=30)
        a[0].set_ylabel("Held-group MAE" if tap else "Split ROC AUC")
        t = pd.DataFrame(current).set_index("variant")
        t[[row["primary_metric"], "masked"]].plot.bar(
            ax=a[1], rot=30, color=["#166a76", "#dc8848"]
        )
        a[1].set_title("Mean prediction per record")
        save(f, name + "-ablations")
    pd.DataFrame(rows).to_csv(bench / "summary.csv", index=False)
    pd.DataFrame(changes).to_csv(bench / "paired.csv", index=False)


if __name__ == "__main__":
    main()
