"""Publish aggregate metadata only after a local artifact and prediction check."""

import csv
import hashlib
import json
from pathlib import Path


def sha(p):
    with p.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def collect():
    items = []
    for row in csv.DictReader(
        Path("models/research/registry.csv").read_text().splitlines()
    ):
        if row["included"] != "True":
            continue
        uid = row["id"]
        base = Path("experiments") / uid
        run = json.loads((base / "run.json").read_text())
        ck = Path("models/research/checkpoints") / uid / "first.joblib"
        scores = json.loads(
            (Path("results/metrics/phase0") / (uid + ".json")).read_text()
        )
        if not (
            run["status"] == "completed"
            and scores["id"] == uid == run["id"]
            and sha(ck) == run["checkpoint"] == row["checkpoint"]
            and sha(Path("results/predictions") / (uid + ".csv")) == run["predictions"]
        ):
            raise ValueError("Unverified run " + uid)
        tap = run["task"] == "tap"
        size = run["bytes"] + run.get("encoder_bytes", 0)
        items.append(
            dict(
                id=uid,
                task=run["task"],
                variant=run["variant"],
                sha256=run["checkpoint"],
                encoder=run.get("encoder"),
                bytes=size,
                dataset="ROC-HCI" if tap else "UCI 395",
                sources=run["input_hashes"],
                split=run["split"]["manifest"],
                preprocessing=run["code"],
                configuration=run.get(
                    "head", run["config"]["tap" if tap else "drawing"]
                ),
                input="ordered source angle feature table"
                if tap
                else "UCI SST RSS and pressure maxima per second, standardized and divided by sqrt(2)"
                if run["variant"] == "trajectory"
                else run.get("representation", run["config"]["geometry"]),
                target="hand rating 0-4" if tap else "tablet PD class",
                metrics=scores["per_record"],
                mean_split=scores["mean_split"],
                status="offline only",
                card="models/research/README.md",
                compatibility="No browser parity. First fold only.",
            )
        )
    if not items:
        raise ValueError("empty registry")
    return items


if __name__ == "__main__":
    path = Path("dashboard/registry.json")
    path.write_bytes((json.dumps(collect(), indent=2, allow_nan=False) + "\n").encode())
    Path("dashboard/registry.sha256").write_text(sha(path) + "\n")
