"""Verify run manifests before copying aggregate metrics to the public site."""

import json
from pathlib import Path

from training.compare import digest


def verify(path, expected):
    if digest(path) != expected:
        raise ValueError(f"Integrity check failed for {path}")


def publish(root=Path("runs"), public=Path("dashboard/static/bench")):
    manifests = {}
    for name in ("drawing", "tapping"):
        folder = root / name
        data = json.loads((folder / "metrics.json").read_text())
        for model, row in data["results"].items():
            if "artifact" in row:
                verify(folder / (model + ".joblib"), row["artifact"])
        manifests[name] = data
    for arch in ("resnet18", "mobilenet_v3_small", "efficientnet_b0"):
        folder = root / arch
        meta = json.loads((folder / "metrics.json").read_text())
        if (
            meta["dataset"] != manifests["drawing"]["sha256"]
            or meta["seed"] != manifests["drawing"]["config"]["seed"]
        ):
            raise ValueError("Incompatible drawing experiment")
        verify(folder / "best.pt", meta["artifact"])
        manifests["drawing"]["results"][arch] = {
            **meta["fixed_threshold"],
            "artifact": meta["artifact"],
            "epochs": meta["epochs_run"],
        }
    for name, data in manifests.items():
        (public / (name + ".json")).write_text(
            json.dumps(data, allow_nan=False, indent=2)
        )


if __name__ == "__main__":
    publish()
