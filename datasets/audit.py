"""Source-specific audit. No cross-source joins or identifying exports."""

import io, json, zipfile
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import LeaveOneGroupOut, StratifiedShuffleSplit
from .acquire import RAW, digest

PRIVATE = Path("datasets/manifests")


def source(name):
    p = RAW / name
    if digest(p) != json.loads(Path("datasets/checksums.json").read_text())[name]:
        raise ValueError("Unknown source")
    return p


def tap():
    d = pd.read_csv(source("severity_dataset_dropped_correlated_columns.csv"))
    g = d.filename.map(lambda s: s.split("-")[0 if s.startswith("NIH") else -3])
    if (
        g.str.strip().eq("").any()
        or d.groupby(g)[["gender", "age", "diagnosed"]].nunique().max().max() > 1
    ):
        raise ValueError("ID ambiguity")
    x = d.loc[:, "wrist_mvmnt_x_median":"acceleration_min_trimmed"].copy()
    if (
        x.shape != (489, 53)
        or x.duplicated().any()
        or not np.isfinite(x).all().all()
        or not d.Rating.isin(range(5)).all()
    ):
        raise ValueError("unexpected data")
    return x, d.Rating.to_numpy(), pd.factorize(g, sort=True)[0]


def spirals():
    with zipfile.ZipFile(source("uci395.zip")) as z:
        paths = sorted(
            n
            for n in z.namelist()
            if n.startswith(("hw_dataset/", "new_dataset/"))
            and n.endswith(".txt")
            and "readme" not in n
        )
        if len(set(paths)) != 77:
            raise ValueError("Unexpected records")
        for i, n in enumerate(paths):
            a = np.loadtxt(io.BytesIO(z.read(n)), delimiter=";")
            if a.shape[1] != 7 or not np.isfinite(a).all():
                raise ValueError("invalid tablet data")
            yield i, int("/parkinson/" in n), a


def task(code):
    seen = {}
    for i, y, a in spirals():
        b = a[a[:, 6] == code]
        if not len(b) or np.any(np.diff(b[:, 5]) <= 0):
            continue
        key = b[:, :2].tobytes()
        if key in seen:
            if seen[key] != y:
                raise ValueError("Duplicate has conflicting label")
            continue
        seen[key] = y
        yield i, y, b


def check(tr, te, g):
    if (
        len(tr) == 0
        or len(te) == 0
        or set(g[tr]) & set(g[te])
        or len(set(tr) | set(te)) != len(g)
    ):
        raise ValueError("Invalid participant partition")


def manifest(name, y, g, cv):
    rows = []
    for k, (tr, te) in enumerate(cv):
        check(tr, te, g)
        rows.append(dict(fold=k, train=tr.tolist(), test=te.tolist()))
    f = PRIVATE / (name + ".json")
    f.write_text(json.dumps(dict(groups=g.tolist(), folds=rows)))
    return dict(
        n=len(g),
        groups=len(set(g)),
        labels=np.bincount(y.astype(int)).tolist(),
        splits=len(rows),
        manifest=digest(f),
    )


def main():
    PRIVATE.mkdir(exist_ok=True, parents=True)
    x, y, g = tap()
    audit = {"tap": manifest("tap", y, g, LeaveOneGroupOut().split(x, y, g))}
    audit["tap"]["rows_per_group"] = (
        pd.Series(g).value_counts().value_counts().to_dict()
    )
    audit["tap"]["model_missing"] = int(x.isna().sum().sum())
    for code in (0, 1):
        records = list(task(code))
        groups = np.array([r[0] for r in records])
        target = np.array([r[1] for r in records])
        name = ["sst", "dst"][code]
        if len({a.tobytes() for _, _, a in records}) != len(groups):
            raise ValueError("duplicate trajectory")
        audit[name] = manifest(
            name,
            target,
            groups,
            StratifiedShuffleSplit(n_splits=50, test_size=0.5, random_state=42).split(
                groups, target
            ),
        )
        audit[name]["nonincreasing_time"] = sum(
            int(np.any(np.diff(a[:, 5]) <= 0)) for _, _, a in records
        )
        audit[name]["duration_ticks"] = np.percentile(
            [np.ptp(a[:, 5]) for _, _, a in records], [0, 50, 100]
        ).tolist()
        audit[name]["missing_cells"] = 0
    # Ancillary local assets, not inputs to either reproduction
    hub = Path("data/processed/hubu_features.csv")
    labels = Path("../HUBU-FIS_FT/videos_FIS/fis_diagnostic.csv")
    if hub.exists() and labels.exists():
        d = pd.read_csv(hub)
        ref = pd.read_csv(labels).set_index("ID").UPDRS
        audit["hubu"] = dict(
            n=len(d),
            groups=d.subject_id.nunique(),
            missing=int(d.isna().sum().sum()),
            labels=d.score.value_counts().to_dict(),
            mismatches=int(
                (d.video.map(lambda v: ref.get(Path(v).stem)) != d.score).sum()
            ),
            sha256=digest(hub),
            source_labels=digest(labels),
            rating_zero_noncontrol=int(
                ((d.score == 0) & ~d.subject_id.str.startswith("CONTROL")).sum()
            ),
        )
    img = Path("data/processed/drawing_manifest.csv")
    if img.exists():
        d = pd.read_csv(img)
        files = [Path(f) for f in d.path if Path(f).is_file()]
        audit["archive"] = dict(
            n=len(d),
            existing=len(files),
            unique_files=len({digest(f) for f in files}),
            groups_inferred=d.subject_id.nunique(),
            missing=int(d.isna().sum().sum()),
            labels=d.label.value_counts().to_dict(),
            sha256=digest(img),
        )
    Path("datasets/audit.json").write_text(json.dumps(audit, indent=2, default=int))
    print(json.dumps(audit, default=int))


if __name__ == "__main__":
    main()
