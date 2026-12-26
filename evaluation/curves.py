"""Post-hoc first-fold loss traces. Only run against locally trained trusted checkpoints."""

import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from evaluation.phase0 import plt, save, fig, load, split, digest, cfg


def main():
    fig.mkdir(parents=True, exist_ok=True)
    f, axes = plt.subplots(1, 3, figsize=(13, 3.6))
    for name, ax in zip(["sst", "dst", "tap"], axes):
        tap = name == "tap"
        variant = "nested22" if tap else "rss+pressure"
        folder = next(
            d
            for d in sorted(
                Path("experiments").glob(f"*-{name}-{variant}-*"), reverse=True
            )
            if json.loads((d / "run.json").read_text())["status"] == "completed"
        )
        meta = json.loads((folder / "run.json").read_text())
        ck = Path("models/research/checkpoints") / folder.name / "first.joblib"
        if meta["checkpoint"] != digest(ck) or meta["config"] != cfg:
            raise ValueError("unverified")
        cols, sc, model = joblib.load(ck)
        x, y, g = load(name)
        fold = split(name, g)[0]
        a = x[cols].to_numpy()
        if tap:
            a = sc.transform(a)
            preds = np.array(
                [
                    model.booster_.predict(a, num_threads=1, num_iteration=i)
                    for i in range(1, model.n_estimators_ + 1)
                ]
            )
        else:
            trees = np.array(
                [tree.predict_proba(a)[:, 1] for tree in model.estimators_]
            )
            preds = trees.cumsum(0) / np.arange(1, len(trees) + 1)[:, None]
        loss = abs(preds - y) ** (1 if tap else 2)
        table = pd.DataFrame(
            {part: loss[:, fold[part]].mean(1) for part in ["train", "test"]},
            index=np.arange(1, len(loss) + 1),
        )
        np.testing.assert_allclose(
            table.iloc[-1],
            pd.read_csv(folder / "folds.csv").loc[0, ["train_loss", "outer_loss"]],
        )
        table.to_csv(folder / "prefix_losses.csv", index_label="trees")
        table.rename(columns={"test": "outer validation"}).plot(ax=ax)
        ax.set(
            title=name.upper() + " | first fold",
            xlabel="Trees included",
            ylabel="MAE" if tap else "Brier",
        )
    save(f, "prefix-loss")


if __name__ == "__main__":
    main()
