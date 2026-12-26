"""Regenerate vector artwork and presentation copies from aggregate inputs."""

from pathlib import Path
import hashlib, json
import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
from matplotlib.patches import FancyBboxPatch

P = Path(__file__).resolve().parents[1]
D = P / "data"
O = P / "figures"
O.mkdir(exist_ok=True)
for f, h in json.loads((D / "checks.json").read_text()).items():
    assert hashlib.sha256((D / f).read_bytes()).hexdigest() == h


def read(k):
    return pd.read_csv(D / (k + ".csv"))


ink, teal, orange = "#172e49", "#00786e", "#af4815"
mpl.rcParams.update(
    {
        "pdf.fonttype": 42,
        "svg.fonttype": "none",
        "font.size": 8,
        "text.color": ink,
        "axes.titlecolor": ink,
        "axes.labelcolor": ink,
        "axes.titlesize": 8.4,
        "axes.titleweight": "bold",
        "axes.spines.right": False,
        "axes.spines.top": False,
        "axes.linewidth": 0.6,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7.5,
        "legend.fontsize": 7,
    }
)


def save(f, key):
    for ext in ["pdf", "svg", "png"]:
        f.savefig(
            O / (key + "." + ext),
            dpi=360,
            bbox_inches="tight",
            pad_inches=0.04,
            facecolor="white",
        )
    plt.close(f)


def canvas(h):
    f, a = plt.subplots(figsize=(7.05, h))
    f.subplots_adjust(0, 0, 1, 1)
    a.axis("off")
    a.set(xlim=(0, 100), ylim=(0, h * 14))
    return f, a


def box(a, x, y, w, h, t, c=ink, dash=False):
    a.add_patch(
        FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle="round,pad=0.05,rounding_size=.6",
            edgecolor=c,
            facecolor={ink: "#eff3f9", teal: "#e6f5f0", orange: "#fff2e5"}[c],
            lw=0.85,
            ls="--" if dash else "-",
        )
    )
    a.text(x + w / 2, y + h / 2, t, ha="center", va="center", fontsize=8, color=c)


def arrow(a, x, y, X, Y):
    a.annotate(
        "",
        (X, Y),
        (x, y),
        arrowprops=dict(arrowstyle="-|>", lw=0.85, color=ink, shrinkA=0, shrinkB=1),
    )


def row(a, y, items, c=ink, dash=False):
    w = (100 - 4 * (len(items) - 1)) / len(items)
    for i, t in enumerate(items):
        x = i * (w + 4)
        box(a, x, y, w, 6, t, c, dash)
        if i:
            arrow(a, x - 4, y + 3, x, y + 3)


def title(a, y, t):
    a.text(0, y, t, fontweight="bold", fontsize=8.5, va="bottom")


f, a = canvas(3.05)
title(a, 40, "A   Offline research   /   separate cohorts and endpoints")
for y, t, u, v, c in [
    (
        32,
        "Camera landmarks\nTemporal summaries",
        "Tapping encoder\n20 inputs",
        "Reported status\nTapping head",
        ink,
    ),
    (
        24,
        "Tablet spirals\nNormalized path",
        "Spiral encoder\n8 inputs",
        "Tablet class\nDrawing head",
        teal,
    ),
]:
    box(a, 0, y, 23, 6, t, c)
    box(a, 27, y, 20, 6, u, c)
    box(a, 76, y, 24, 6, v, c)
    for i, j in [(23, 27), (47, 51), (72, 76)]:
        arrow(a, i, y + 3, j, y + 3)
box(a, 51, 24, 21, 14, "6 latent units\nShared weights\nor separate maps\nNo data join")
title(a, 19.6, "B   Browser measurement   /   no disease score")
row(
    a,
    12,
    [
        "Camera hand landmarks\nSpiral or wave paths",
        "Signal and stroke\nquality checks",
        "Describe motion\nor request a retry",
    ],
    teal,
)
box(a, 0, 3, 47, 6, "Offline explanation\nHeld-out feature occlusion")
box(
    a,
    51,
    3,
    49,
    6,
    "Future only: quality-aware patient fusion\nRequires linked visits and compatible labels",
    orange,
    True,
)
save(f, "architecture")
f, a = canvas(2.25)
title(a, 28, "Unpaired training   /   arrows follow data within each source")
for y, c, t, u in [
    (20, ink, "Tapping groups\nn = 230", "Self-report"),
    (11, teal, "Spiral file groups\nn = 75", "Tablet label"),
]:
    row(
        a,
        y,
        [
            t,
            "Input map\n12 units",
            "Embedding\n6 units",
            u + "\nBinary loss",
            "Held-out\n" + u.lower(),
        ],
        c,
    )
box(
    a,
    0,
    1,
    48,
    6,
    "Tie embedding weights across tasks\nNo paired examples or cross-task positives",
)
box(
    a,
    52,
    1,
    48,
    6,
    "Within each source only\nOptional triplet, contrast or prototype loss",
    teal,
)
save(f, "learning")
for name, head, t, u in [
    (
        "tapping",
        "Finger tapping",
        [
            "Camera video",
            "Landmarks\n4, 8, 0, 9",
            "Tip distance\nper palm",
            "Median filter\nTap cycles",
            "Motion summary\nor retry",
        ],
        [
            "Source angle\nsummaries",
            "Hand-specific\nbiomarkers",
            "Bilateral means\nand gaps",
            "Fold-specific\nmodel",
            "Reported-status\nscore",
        ],
    ),
    (
        "drawing",
        "Drawing",
        [
            "Spiral or wave\npointer path",
            "Time and\ncoverage checks",
            "Path and speed\nsummaries",
            "Measurement\nor retry",
        ],
        [
            "Tablet spiral\ncoordinates",
            "Unit span and\narc resampling",
            "Pressure-free\ngeometry",
            "Offline tablet\nclassification",
        ],
    ),
    (
        "design",
        "Evaluation",
        [
            "Separate sources",
            "Five grouped\nouter folds",
            "Three inner\nfolds",
            "Calibration from\ninner scores",
            "Outer test\nonce per group",
        ],
        [
            "Training-label\nshuffles",
            "Fixed target\nfolds",
            "Compare raw\nfold AUROC",
            "Inspect nuisance\nand guide effects",
        ],
    ),
]:
    f, a = canvas(1.64)
    title(
        a,
        20,
        head
        + (
            "   /   group separation"
            if name == "design"
            else "   /   browser measurements"
        ),
    )
    row(a, 12, t)
    title(
        a,
        8,
        "Mechanism checks"
        if name == "design"
        else "Offline research   /   separate inputs",
    )
    row(a, 0, u, teal)
    save(f, name)
f, a = canvas(1.7)
title(a, 20, "Proposed only   /   no fitting or clinical use")
row(
    a,
    12,
    [
        "Consent and\nsame visit",
        "Camera and spiral\nquality checks",
        "Compatible targets\nand calibration",
        "Gated model\nor abstain",
    ],
    orange,
    True,
)
box(
    a,
    0,
    1,
    100,
    6,
    "Stop if a task is missing, timing is incompatible, recording quality is inadequate or disagreement exceeds a locked limit.",
    orange,
    True,
)
save(f, "future")

m = read("new_metrics").set_index(["scope", "arm"])
f, axes = plt.subplots(1, 2, figsize=(7.05, 1.72), layout="constrained")
for ax, scope, title_, arms in zip(
    axes,
    ["tap", "steady"],
    ["A   Reported status (230)", "B   Steady spiral class (75)"],
    [
        [
            ("Age", "age"),
            ("Recorded gender", "gender"),
            ("Demographics", "nuisance"),
            ("Motor dropout", "mask"),
            ("Motor + demo.", "plus"),
        ],
        [
            ("Geometry", "linear"),
            ("Geometry + time", "time"),
            ("Shared geometry", "shared"),
            ("Pressure only", "pressure"),
            ("All three groups", "all"),
        ],
    ],
):
    for i, (name, k) in enumerate(arms):
        r = m.loc[scope, k]
        c = teal if scope == "steady" else ink
        ax.plot([r.auc_lo, r.auc_hi], [i] * 2, c=c, lw=1.25)
        ax.scatter(r.auc, i, c=c, s=18)
    ax.set(
        yticks=range(5),
        yticklabels=[x for x, k in arms],
        ylim=(4.5, -0.5),
        xlim=(0.44, 1.02),
        xticks=[0.5, 0.6, 0.7, 0.8, 0.9, 1],
        xlabel="Pooled AUROC",
    )
    ax.axvline(0.5, color="gray", ls=":", lw=0.8)
    ax.set_title(title_, loc="left")
save(f, "ranking")
aux = read("auxiliary")
f, axes = plt.subplots(1, 2, figsize=(7.05, 1.64), layout="constrained")
for ax, key, name in zip(axes, ["tap", "spiral"], ["A   Tapping", "B   Spiral"]):
    q = aux[aux.domain == key].mean_fold_auc.to_numpy()
    ax.hist(q[1:], bins=10, color="#a4c6c4", edgecolor=ink, lw=0.55)
    ax.axvline(q[0], color=orange, lw=1.7, ls="--")
    ax.set_title(
        name + "   |   " + str(sum(q[1:] >= q[0])) + "/39 at or above observed",
        loc="left",
    )
    ax.set(xlabel="Mean raw fold AUROC", ylabel="Shuffles")
    ax.ticklabel_format(useOffset=False)
save(f, "shuffle")
f, axes = plt.subplots(2, 3, figsize=(7.05, 4.25), layout="constrained")
curves = read("curves")
for axesrow, key, names in zip(
    axes,
    ["tap", "spiral"],
    [
        [("mask", "Motor"), ("nuisance", "Demographic"), ("plus", "Combined")],
        [("shared", "Shared"), ("pressure", "Pressure"), ("all", "All three")],
    ],
):
    for ax, k, x, y in zip(
        axesrow,
        ["roc", "pr", "cal"],
        ["False positive rate", "Recall", "Mean score"],
        ["Sensitivity", "Precision", "Observed fraction"],
    ):
        if k != "pr":
            ax.plot([0, 1], [0, 1], ":", color="gray", lw=0.8)
        for (arm, label), c, ls in zip(names, [ink, orange, teal], ["-", "--", "-."]):
            v = curves.query("domain==@key and arm==@arm and curve==@k")
            ax.plot(
                v.x,
                v.y,
                ls,
                color=c,
                label=label,
                lw=1.1,
                marker="o" if k == "cal" else None,
                ms=3,
                drawstyle="steps-pre" if k == "pr" else "default",
            )
        ax.set(
            xlabel=x,
            ylabel=y,
            xlim=(-0.02, 1.02),
            ylim=(-0.02, 1.03),
            xticks=[0, 0.5, 1],
        )
        ax.set_title(
            ("Tapping" if key == "tap" else "Spiral") + " / " + k.upper(), loc="left"
        )
        if k == "roc":
            ax.legend(loc="lower right", frameon=False)
save(f, "curves")
f, axes = plt.subplots(1, 2, figsize=(7.05, 2.12), layout="constrained")
keys = ["linear", "shared", "triplet", "both_inv", "both_shape", "pressure", "all"]
a, b = axes
for i, k in enumerate(keys):
    v = [m.loc[s, k].bal for s in ["steady68", "blink"]]
    a.plot(v, [i, i], color="gray", lw=0.8)
    for j, (c, mk) in enumerate([(ink, "o"), (orange, "x")]):
        a.scatter(
            v[j],
            i,
            marker=mk,
            s=22,
            c=c,
            label=["Steady", "Blinking"][j] if i == 0 else None,
        )
a.set(
    yticks=range(7),
    yticklabels=[
        "Geometry",
        "Shared",
        "Triplet",
        "Both: turns",
        "Both: shape",
        "Pressure",
        "All three",
    ],
    ylim=(7.7, -0.6),
    xlim=(0.39, 1.01),
    xlabel="Balanced accuracy",
)
a.legend(ncol=2, frameon=False, loc="lower right")
a.set_title("A   Same 68 file groups", loc="left")
ac = (
    read("acquisition")
    .query('scope=="all"')
    .set_index("arm")
    .loc[
        [
            "blank",
            "batch",
            "acquisition_proxies",
            "unit_arc_rss",
            "pressure",
            "ink",
            "source",
        ]
    ]
)
b.barh(range(7), ac.mean_auc, color=teal, height=0.55)
b.set(
    yticks=range(7),
    yticklabels=["Blank", "Batch", "Proxies", "Unit arc", "Pressure", "Ink", "Source"],
    ylim=(6.6, -0.6),
    xlabel="Mean fold AUROC",
    xlim=(0, 1.02),
)
b.set_title("B   Acquisition controls (75)", loc="left")
save(f, "guide")
f, (a, b) = plt.subplots(1, 2, figsize=(7.05, 2.02), layout="constrained")
v = (
    read("attribution")
    .query('domain=="spiral" and arm=="shared"')
    .sort_values("absolute_shift")
)
a.barh(v.feature, v.absolute_shift, color=ink, height=0.55)
a.set(xlabel="Mean absolute score change")
a.set_title("A   Spiral feature occlusion", loc="left")
q = read("quality").pivot(index="kind", columns="perturbation", values="measured")
names = [
    "clean",
    "missing_10pct",
    "missing_20pct",
    "gap_400ms",
    "12fps",
    "half_path",
    "duplicate_time",
    "sparse",
]
v = q.loc[["Left", "Spiral", "Wave"], names].T
b.imshow(v, cmap="Greys", aspect="auto", vmin=0, vmax=35)
for (i, j), n in np.ndenumerate(v.to_numpy()):
    b.text(
        j,
        i,
        str(int(n)) if np.isfinite(n) else "–",
        ha="center",
        va="center",
        color="white" if n > 15 else ink,
    )
b.set(
    xticks=range(3),
    xticklabels=["Hand", "Spiral", "Wave"],
    yticks=range(8),
    yticklabels=[
        "Clean",
        "10% missing",
        "20% missing",
        "400 ms gap",
        "12 fps",
        "Half path",
        "Repeated time",
        "Sparse",
    ],
)
b.set_title("B   Measured out of 30", loc="left")
save(f, "reliability")
