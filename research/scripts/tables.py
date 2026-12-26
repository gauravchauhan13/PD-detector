from pathlib import Path
import pandas as pd
import numpy as np
import json, hashlib

P = Path(__file__).resolve().parents[1]
D = P / "data"
T = P / "tables"
T.mkdir(exist_ok=True)
for f, h in json.loads((D / "checks.json").read_text()).items():
    assert hashlib.sha256((D / f).read_bytes()).hexdigest() == h


def read(k):
    return pd.read_csv(D / (k + ".csv"))


def fmt(x):
    return f"{x:.3f}".replace("0.", ".", 1) if abs(x) < 1 else f"{x:.3f}"


def tab(key, title, cols, rows, wide=False):
    env = "table*" if wide else "table"
    lines = [
        r"\begin{" + env + "}[!t]",
        r"\caption{" + title + r"}\label{tab:" + key + "}",
        r"\centering\footnotesize\setlength{\tabcolsep}{3pt}",
        r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}l"
        + "r" * (len(cols) - 1)
        + r"@{}}\toprule",
        " & ".join(cols) + r"\\\midrule",
    ]
    for r in rows:
        assert len(r) == len(cols)
        lines.append(" & ".join(map(str, r)) + r"\\")
    lines.extend([r"\bottomrule\end{tabular*}", r"\end{" + env + "}"])
    if key not in ("arms", "tap", "guide"):
        lines[0] = r"\begin{fixedtable}"
        lines[-1] = r"\end{fixedtable}"
    (T / (key + ".tex")).write_text("\n".join(lines) + "\n")


m = read("metrics").set_index(["domain", "arm"])
n = read("new_metrics").set_index(["scope", "arm"])
names = dict(
    linear="Logistic",
    mask="Input dropout",
    shared="Shared",
    independent="Independent",
    contrast="Contrastive",
    triplet="Triplet",
    prototype="Prototype",
    nuisance="Covariates",
    source="Source",
    mean="Means",
    adjust="Adjusted",
    temporal="Temporal CNN",
    time="Shape + time",
    age="Age",
    gender="Gender",
    expanded="Expanded",
    plus="Combined",
    weighted="Weighted",
    boost="Boosting",
    ordinal="Rating projection",
    pressure="Pressure",
    kin="Timing",
    invariant="Turns",
    invkin="Turns + time",
    both_inv="Two-guide turns",
    both_shape="Two-guide shape",
    all="Shape + time + pressure",
)


def ci(r):
    l, h = (r.lo, r.hi) if "lo" in r else (r.auc_lo, r.auc_hi)
    return fmt(r.auc) + " [" + fmt(l) + ", " + fmt(h) + "]"


tab(
    "arms",
    "Held-out AUROC and 95\\% intervals by endpoint",
    ["Model", "Reported status", "Steady spiral"],
    [
        [names[k]] + [ci(m.loc[d, k]) for d in ["tap", "spiral"]]
        for k in "linear independent shared triplet contrast prototype mask".split()
    ],
)


def summary(s, arms):
    for a in arms.split():
        r = n.loc[s, a]
        yield [names[a], ci(r), fmt(r.bal), fmt(r.spec), fmt(r.brier)]


tab(
    "tap",
    "Reported-status controls and extensions (230 groups)",
    ["Input or method", "AUROC [95\\% CI]", "BA", "Spec.", "Brier"],
    summary("tap", "age gender nuisance mask expanded plus weighted boost ordinal"),
)
tab(
    "guide",
    "Spiral ablations and guide shift. AUROC on 75 steady files, balanced accuracy on 68 matched files.",
    ["Method", "AUROC", "Steady BA", "Blink BA"],
    [
        [
            names[k],
            fmt(n.loc["steady", k].auc),
            fmt(n.loc["steady68", k].bal),
            fmt(n.loc["blink", k].bal),
        ]
        for k in "linear shared triplet time kin invariant invkin both_inv both_shape pressure all".split()
    ],
)
headers = [
    "Model",
    "AUROC",
    "AP",
    "BA",
    "Sens.",
    "Spec.",
    "F1",
    "Brier",
    "ECE",
    "TN",
    "FP",
    "FN",
    "TP",
]


def details(g):
    for a, r in g.iterrows():
        yield (
            [names[a]]
            + [fmt(r[k]) for k in "auc ap bal sens spec f1 brier ece".split()]
            + [int(r[k]) for k in "tn fp fn tp".split()]
        )


for s, src, domain in [
    ("tap", "reported status", "tap"),
    ("steady", "steady tablet class", "spiral"),
    ("blink", "blinking tablet class", "spiral"),
]:
    g = n.loc[s]
    if s != "blink":
        g = pd.concat([m.loc[domain], g.loc[~g.index.isin(m.loc[domain].index)]])
    tab(
        "full" + s,
        src.capitalize() + ", " + str(int(g.n.iloc[0])) + " held-out groups",
        headers,
        details(g),
        True,
    )
delta = read("new_delta")
rows = []
for key, label in [
    ("tap", "All"),
    ("matched", "Matched"),
    ("55-75", "55--75"),
    ("male", "Male"),
    ("female", "Female"),
]:
    r = delta.query(
        'scope==@key and arm=="plus" and ref=="nuisance" and metric=="auc"'
    ).iloc[0]
    rows.append(
        [
            label,
            int(n.loc[key, "plus"].n),
            *[fmt(n.loc[key, k].auc) for k in ["nuisance", "mask", "plus"]],
            fmt(r["diff"]) + " [" + fmt(r.lo) + ", " + fmt(r.hi) + "]",
        ]
    )
tab(
    "sub",
    "Reported status by subgroup. Change adds motor inputs to demographics.",
    ["Subset", "N", "Demo.", "Motor", "Both", "Change [95\\% CI]"],
    rows,
)
ac = read("acquisition")
tab(
    "conf",
    "Repeated forest controls. Means and repeat ranges.",
    ["Scope", "Input", "AUROC", "Min.", "Max."],
    [
        [
            {"all": "All", "original": "First", "batch_among_PD": "Batch"}[r.scope],
            r.arm.replace("_", " "),
            fmt(r.mean_auc),
            fmt(r.min_repeat_auc),
            fmt(r.max_repeat_auc),
        ]
        for r in ac.itertuples()
    ],
)
aux = read("auxiliary")
rows = []
for key, g in aux.groupby("domain"):
    x = g.mean_fold_auc.values
    rows.append(
        [
            key.capitalize(),
            fmt(x[0]),
            fmt(np.median(x[1:])),
            sum(x[1:] == x[0]),
            sum(x[1:] > x[0]),
        ]
    )
tab(
    "neg",
    "Auxiliary labels shuffled 39 times per target",
    ["Target", "Observed", "Median null", "Equal", "Higher"],
    rows,
)
st = read("new_stress")
tab(
    "stress",
    "Shared geometry score stability",
    ["Change", "N", "Mean abs.", "Max. abs.", "Flips"],
    [
        [r.test, int(r.n), fmt(r.shift), fmt(r.maximum), int(r.flips)]
        for r in st.query('arm=="shared"').itertuples()
    ],
)
