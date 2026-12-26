"""Post-hoc contribution of local pressure maxima to first-fold forest scores."""

import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from scipy.signal import find_peaks
from datasets.audit import task, digest
from evaluation.phase0 import fig, plt, save, load, split, bench


def main():
    f, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
    table = []
    runs = pd.read_csv(bench / "summary.csv")
    for ax, name in zip(axes, ["sst", "dst"]):
        uid = runs[(runs.task == name) & (runs.variant == "rss+pressure")].id.item()
        ck = Path("models/research/checkpoints") / uid / "first.joblib"
        if (
            digest(ck)
            != json.loads((Path("experiments") / uid / "run.json").read_text())[
                "checkpoint"
            ]
        ):
            raise ValueError("Checkpoint mismatch")
        cols, _, model = joblib.load(ck)
        x, y, g = load(name)
        te = split(name, g)[0]["test"]
        a = x[cols].to_numpy()[te]
        p = model.predict_proba(a)[:, 1]
        saved = pd.read_csv(Path("results/predictions") / (uid + ".csv"))
        np.testing.assert_allclose(p, saved[saved.fold == 0].prediction)
        counts = []
        for _, _, trace in task(0 if name == "sst" else 1):
            t = trace[:, 5] - trace[0, 5]
            peaks = find_peaks(trace[:, 3])[0]
            counts.append(
                np.histogram(t[peaks] / t[-1], bins=np.linspace(0, 1, 11))[0]
                / (t[-1] / 1000)
            )
        rates = np.asarray(counts)[te]
        np.testing.assert_allclose(rates.sum(1), a[:, cols.index("pressure")])
        for label, color in zip([0, 1], ["#177979", "#c86925"]):
            changes = []
            for j in range(10):
                b = a.copy()
                b[:, cols.index("pressure")] -= rates[:, j]
                change = (p - model.predict_proba(b)[:, 1])[y[te] == label]
                changes.append(change.mean())
                table.append(
                    dict(
                        id=uid,
                        label=label,
                        fold=0,
                        decile=j + 1,
                        n=len(change),
                        mean_delta=change.mean(),
                        mean_absolute=np.abs(change).mean(),
                    )
                )
            ax.plot(
                range(1, 11), changes, "o-", color=color, label=["Control", "PD"][label]
            )
        ax.set(
            title=name.upper() + " | fold 0",
            xlabel="Drawing time decile",
            xticks=range(1, 11),
        )
        ax.axhline(0, color="gray", linestyle="--")
        ax.legend()
    axes[0].set_ylabel(
        "Mean score change after removing peaks\n(original minus perturbed)"
    )
    pd.DataFrame(table).to_csv(bench / "pressure_windows.csv", index=False)
    save(f, "pressure-windows")


if __name__ == "__main__":
    main()
