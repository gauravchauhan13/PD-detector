"""Optional local export. Never exports participant keys, predictions or weights."""

from pathlib import Path
import json, hashlib, shutil
import numpy as np
import pandas as pd
from sklearn.metrics import (
    roc_curve,
    precision_recall_curve,
    roc_auc_score,
    average_precision_score,
)

P = Path(__file__).resolve().parents[1]
R = P.parent
D = P / "data"
D.mkdir(exist_ok=True)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


A = R / "results"
B = R / "increment/results"
files = {
    **{
        k: A / (k + ".csv")
        for k in "metrics contrasts quality auxiliary attribution seeds".split()
    },
    **{"new_" + k: B / (k + ".csv") for k in "metrics delta stress".split()},
    "acquisition": R.parent / "parkinsons_ai/results/confounds/controls.csv",
}
for k, p in files.items():
    assert not {"id", "participant", "score", "label", "filename"}.intersection(
        pd.read_csv(p).columns
    )
    shutil.copyfile(p, D / (k + ".csv"))
reg = json.loads((A / "registry.json").read_bytes())
inc = json.loads((B / "registry.json").read_bytes())
private = R / "private"
assert sha(private / "heldout.npz") == reg["oof_hash"]
assert sha(private / "nt02/scores.npz") == inc["oof"]
cache = private / "nt02" / ("features-" + inc["models"][0]["cache"] + ".npz")
assert sha(cache) == cache.with_suffix(".sha256").read_text().strip()
z = np.load(cache, allow_pickle=False)
old = np.load(private / "heldout.npz", allow_pickle=False)
new = np.load(private / "nt02/scores.npz", allow_pickle=False)
rows = []
t = pd.read_csv(B / "metrics.csv")
for j, (domain, arms) in enumerate(
    [("tap", ["mask", "nuisance", "plus"]), ("spiral", ["shared", "pressure", "all"])]
):
    y = z[domain]
    assert (len(y), y.sum()) == [(230, 156), (75, 60)][j]
    for arm in arms:
        p = (
            new[arm + "_score"]
            if arm in ("plus", "all", "pressure")
            else old[f"{arm}_{j}_score"]
        )
        r = t[(t.scope == ["tap", "steady"][j]) & (t.arm == arm)].iloc[0]
        np.testing.assert_allclose(
            [roc_auc_score(y, p), average_precision_score(y, p)],
            [r.auc, r.ap],
            atol=1e-8,
        )
        x, v, _ = roc_curve(y, p)
        pr, rec, _ = precision_recall_curve(y, p)
        for kind, a, b in [("roc", x, v), ("pr", rec, pr)]:
            rows.extend((domain, arm, kind, i, k, 0) for i, k in zip(a, b))
        for b in range(5):
            m = np.minimum((p * 5).astype(int), 4) == b
            if m.sum() >= 5:
                rows.append((domain, arm, "cal", p[m].mean(), y[m].mean(), m.sum()))
pd.DataFrame(rows, columns=["domain", "arm", "curve", "x", "y", "count"]).to_csv(
    D / "curves.csv", index=False, float_format="%.8g"
)
print(
    "Tapping age and recorded male counts",
    [
        (z["demo"][z["tap"] == v].mean(0)[0], z["demo"][z["tap"] == v, 1].sum())
        for v in [1, 0]
    ],
)
(D / "checks.json").write_text(
    json.dumps({f.name: sha(f) for f in sorted(D.glob("*.csv"))}, indent=2)
)
