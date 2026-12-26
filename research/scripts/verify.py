"""Independent aggregate checks and validation of the generated PDF and bibliography."""

from pathlib import Path
import os, re, json, hashlib
import pandas as pd
import numpy as np
import pymupdf as pdf

os.chdir(Path(__file__).resolve().parents[1])


def read(p):
    return Path(p).read_text(encoding="utf8")


for f, h in json.loads(read("data/checks.json")).items():
    assert hashlib.sha256((Path("data") / f).read_bytes()).hexdigest() == h


def df(k):
    return pd.read_csv("data/" + k + ".csv")


base = df("metrics")
new = df("new_metrics")
for x in [base, new]:
    assert (x.n == x[["tp", "tn", "fp", "fn"]].sum(axis=1)).all()
    assert np.allclose(x.bal, (x.tp / (x.tp + x.fn) + x.tn / (x.tn + x.fp)) / 2)
    assert np.allclose(x.spec, x.tn / (x.tn + x.fp))
    assert np.allclose(x.f1, 2 * x.tp / (2 * x.tp + x.fp + x.fn))
for domain, scope in [("tap", "tap"), ("spiral", "steady")]:
    a = base[base.domain == domain].set_index("arm")
    b = new[new.scope == scope].set_index("arm")
    common = a.index.intersection(b.index)
    for k in "auc ap bal brier spec sens ece".split():
        assert np.allclose(a.loc[common, k], b.loc[common, k], atol=1e-7)
    for r in df("contrasts").query("domain==@domain").itertuples():
        assert (
            abs(a.loc[r.arm, "auc"] - a.loc["independent", "auc"] - r.auc_delta) < 1e-6
        )
    for arm in df("curves").query("domain==@domain").arm.unique():
        v = df("curves").query("domain==@domain and arm==@arm")
        roc = v[v.curve == "roc"]
        pr = v[v.curve == "pr"]
        assert abs(np.trapezoid(roc.y, roc.x) - b.loc[arm, "auc"]) < 1e-6
        assert abs(-sum(np.diff(pr.x) * pr.y.values[:-1]) - b.loc[arm, "ap"]) < 1e-6
x = new.set_index(["scope", "arm"])
for _, r in df("new_delta").iterrows():
    a, b = r.scope, r.scope
    ref = r.ref
    if a == "change":
        a, b, ref = "blink", "steady68", ref.removeprefix("steady_")
    assert (
        abs(x.loc[(a, r.arm), r.metric] - x.loc[(b, ref), r.metric] - r["diff"]) < 1e-6
    )
for key, expected in [("tap", 20), ("spiral", 39)]:
    v = (
        df("auxiliary")
        .query("domain==@key")
        .sort_values("shuffle")
        .mean_fold_auc.values
    )
    assert len(v) == 40 and sum(v[1:] >= v[0]) == expected
assert df("quality").synthetic_trials.sum() == 540 and len(df("acquisition")) == 18
assert (x.loc["steady68", "shared"].tn, x.loc["blink", "shared"].tn) == (10, 5)
assert round(x.loc["tap", "plus"].auc - x.loc["tap", "nuisance"].auc, 3) == -0.036
bib = set(re.findall(r"@\w+\{([^,]+),", read("references.bib")))
body = read("main.tex") + read("results.tex")
cited = {
    k for group in re.findall(r"\\cite\{([^}]+)\}", body) for k in group.split(",")
}
assert len(bib) == 22 and bib == cited == set(
    re.findall(r"\\bibitem\{([^}]+)\}", read("main.bbl"))
)
assert "IEEEtran.bst" in read("main.blg")
for root in ("main", "supplement"):
    log = read(root + ".log")
    assert "Document Class: IEEEtran" in log
    assert not re.search(
        r"Overfull|Missing character|undefined references|Citation .* undefined|multiply defined",
        log,
    )
    doc = pdf.open(root + ".pdf")
    for p in doc:
        assert "??" not in p.get_text()
        assert all(
            t[0] > 10
            and t[1] > 10
            and t[2] < p.rect.width - 10
            and t[3] < p.rect.height - 10
            for t in p.get_text("words")
        )
        assert all(doc.extract_font(f[0])[3] for f in p.get_fonts())
    print(root, len(doc), "pages, embedded fonts, bounded text")
assert len(pdf.open("NeuroTrace-Research-Summary.pdf")) == 1
assert len(list(Path("figures").glob("*.pdf"))) == 11
print(
    "Verified 22 citations, paired changes, class counts, six ROC/PR pairs, quality counts and shuffle tails."
)
