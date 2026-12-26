"""Generate benchmark and registry tables without exporting individual scores."""

import json
from pathlib import Path
import pandas as pd
from datasets.audit import digest

root = Path("results/benchmarks/phase0")
metrics = Path("results/metrics/phase0")
df = pd.read_csv(root / "summary.csv")
published = pd.read_csv("configs/published.csv")
published["reconstruction"] = [
    df.set_index(["task", "variant"]).loc[(r.task, r.variant), r.metric]
    for r in published.itertuples()
]
published.to_csv(root / "reproduction.csv", index=False)


def md(t):
    def fmt(x):
        if pd.isna(x):
            return "—"
        if isinstance(x, float):
            return f"{x:.4f}"
        return str(x)

    return "\n".join(
        ["| " + " | ".join(t.columns) + " |", "|" + "---|" * len(t.columns)]
        + [
            "| " + " | ".join(map(fmt, row)) + " |"
            for row in t.itertuples(index=False, name=None)
        ]
    )


lines = [
    "# Generated evidence tables",
    "Different protocols prevent direct ranking against published values. Refer to the [reproduction notes](BASELINE_REPRODUCTION.md).",
    "## Published anchors and reconstruction",
    md(published),
    "## Internal performance",
    "Intervals cover the named primary metric on per-record predictions. Masked values use that metric. See the [technical report](TECHNICAL_REPORT.md) for the coverage, masking and resampling definitions.",
    md(
        df[
            [
                "task",
                "variant",
                "accuracy",
                "specificity",
                "primary_metric",
                "mae",
                "qwk",
                "roc_auc",
                "low",
                "high",
                "masked",
                "brier",
                "ece",
            ]
        ]
    ),
    "## Paired differences",
    md(pd.read_csv(root / "paired.csv")),
    "## Computational costs",
    "Median model call time per row in microseconds excludes preprocessing and CNN extraction. File sizes are bytes. Elapsed times are seconds and include CPU contention.",
    md(df[["id", "median_us", "checkpoint_bytes", "seconds"]]),
]
Path("reports/TABLES.md").write_text("\n\n".join(lines) + "\n", encoding="utf8")
registry = []
for path in sorted(Path("experiments").glob("*/run.json")):
    m = json.loads(path.read_text())
    if m.get("config", {}).get("protocol") != "NT-P0-v1":
        continue
    uid = m["id"]
    ck = Path("models/research/checkpoints") / uid
    if m["status"] == "completed":
        if digest(ck / "first.joblib") != m["checkpoint"]:
            raise ValueError(uid)
        equivalent = (
            df[(df.task == m["task"]) & (df.variant == m["variant"])].iloc[0].id
        )
        source = json.loads((Path("experiments") / equivalent / "run.json").read_text())
        if equivalent != uid and all(
            source[k] == m[k] for k in ("checkpoint", "predictions")
        ):
            details = json.loads((metrics / (equivalent + ".json")).read_text())
            details.update(id=uid, identical_to=equivalent)
            (metrics / (uid + ".json")).write_text(json.dumps(details, indent=2))
            (ck / "meta.json").write_text(
                json.dumps(
                    dict(
                        **m,
                        availability="experimental offline only",
                        threshold=0.5,
                        validation_metrics=details,
                        artifact_file="first.joblib",
                    ),
                    indent=2,
                )
            )
    registry.append(
        dict(
            id=uid,
            status=m["status"],
            included=uid in df.id.values,
            checkpoint=m.get("checkpoint"),
            failure=m.get("reason"),
            live=False,
        )
    )
pd.DataFrame(registry).to_csv("models/research/registry.csv", index=False)
