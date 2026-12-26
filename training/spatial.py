"""Matched representations of UCI SST, exploratory, no tuning."""

import time, json, platform, sys, uuid, random
from datetime import datetime, timezone
from pathlib import Path
import joblib
import torch
import torchvision as tv
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, __version__ as pillow
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from training.phase0 import load, split, cfg, digest, task

HASH = "7f5810bc96def8f7552d5b7e68d53c4786f81167d28291b21c0d90e1fca14934"


def raster(a):
    xy = a[:, :2]
    points = (xy - (xy.max(0) + xy.min(0)) / 2) * 200 / np.ptp(xy, axis=0).max() + 112
    img = Image.new("RGB", (224, 224), "white")
    ImageDraw.Draw(img).line([tuple(p) for p in points], fill="black", width=2)
    return img


def extract():
    weights = tv.models.EfficientNet_B0_Weights.IMAGENET1K_V1
    path = Path(torch.hub.get_dir()) / "checkpoints" / weights.url.split("/")[-1]
    if not path.exists():
        path.parent.mkdir(exist_ok=True, parents=True)
        torch.hub.download_url_to_file(weights.url, str(path), hash_prefix=HASH)
    if digest(path) != HASH:
        raise ValueError("Unknown encoder")
    net = tv.models.efficientnet_b0(weights=weights).features.eval()
    images = torch.stack([weights.transforms()(raster(a)) for _, _, a in task(0)])
    with torch.no_grad():
        return torch.cat([net(b) for b in images.split(8)])


def cam(features, head, scaler, div, folder):
    # Final feature maps. Gradient through global pooling and the fitted linear head.
    z = features.detach().requires_grad_()
    w = torch.tensor(head.coef_[0] / scaler.scale_ / div, dtype=z.dtype)
    margin = (z.mean((2, 3)) * w).sum()
    alpha = torch.autograd.grad(margin, z)[0].mean((2, 3), keepdim=True)
    heat = (z * alpha).sum(1).relu()
    mean = (heat / heat.amax((1, 2), keepdim=True).clamp(min=1e-10)).mean(0)
    np.savetxt(folder / "cam.csv", mean.detach().numpy(), delimiter=",")


def train(v, base):
    now = datetime.now(timezone.utc)
    uid = now.strftime("%Y%m%dT%H%M%S") + "-sst-" + v + "-" + uuid.uuid4().hex[:6]
    print(uid, flush=True)
    folder = Path("experiments") / uid
    folder.mkdir()
    ck = Path("models/research/checkpoints") / uid
    ck.mkdir(parents=True)
    file = ck / "first.joblib"
    info = {k: base[k] for k in ["task", "split", "input_hashes", "config"]}
    info.update(
        id=uid,
        status="running",
        code=digest(Path(__file__)),
        parent_code=digest(Path("training/phase0.py")),
        variant=v,
        device="CPU",
        cpu=platform.processor(),
        threads=4,
        python=sys.version,
        platform=platform.platform(),
        versions={
            **base["versions"],
            "torch": torch.__version__,
            "torchvision": tv.__version__,
            "pillow": pillow,
        },
        encoder=None if v == "trajectory" else HASH,
        representation="224 RGB centered 200px bounding square, 2px line, V1 transforms, frozen B0 GAP. Standardize then divide by sqrt block width.",
        head=LogisticRegression(
            class_weight="balanced", random_state=42, max_iter=1000
        ).get_params(),
    )
    log = folder / "run.json"
    log.write_text(json.dumps(info, indent=2))
    start = time.monotonic()
    try:
        x, y, g = load("sst")
        folds = split("sst", g)
        desc = x[["rss", "pressure"]].to_numpy()
        t = time.perf_counter()
        if v != "trajectory":
            features = extract()
            emb = features.mean((2, 3)).numpy()
            arr = emb if v == "raster" else np.column_stack([emb, desc])
        else:
            arr = desc
        info["encoder_setup_and_batch_seconds"] = time.perf_counter() - t
        div = np.sqrt(
            np.array(
                ([1280] * 1280 if v != "trajectory" else [])
                + ([2] * 2 if v != "raster" else [])
            )
        )
        rows = []
        stats = []
        for f in folds:
            tr, te, k = f["train"], f["test"], f["fold"]
            t = time.perf_counter()
            sc = StandardScaler().fit(arr[tr])
            a = sc.transform(arr) / div
            head = LogisticRegression(**info["head"]).fit(a[tr], y[tr])
            elapsed = time.perf_counter() - t
            t = time.perf_counter()
            p = head.predict_proba(a[te])[:, 1]
            us = (time.perf_counter() - t) * 1e6 / len(te)
            b = a[te].copy()
            if v != "raster":
                b[:, -1] = np.median(a[tr, -1])
            stress = head.predict_proba(b)[:, 1]
            rows.append(
                pd.DataFrame(
                    dict(
                        row=te,
                        group=g[te],
                        fold=k,
                        truth=y[te],
                        prediction=p,
                        stress=stress,
                    )
                )
            )
            stats.append(
                dict(
                    fold=k,
                    fit_seconds=elapsed,
                    us_per_row=us,
                    train_loss=np.mean((head.predict_proba(a[tr])[:, 1] - y[tr]) ** 2),
                    outer_loss=np.mean((p - y[te]) ** 2),
                )
            )
            if k == 0:
                joblib.dump((sc, div, head), file, compress=3)
                s, d, h = joblib.load(file)
                np.testing.assert_allclose(
                    h.predict_proba(s.transform(arr[te]) / d)[:, 1], p
                )
                if v == "raster":
                    cam(features[te], head, sc, div, folder)
        dest = Path("results/predictions") / (uid + ".csv")
        pd.concat(rows).to_csv(dest, index=False)
        pd.DataFrame(stats).to_csv(folder / "folds.csv", index=False)
        info.update(
            status="completed",
            predictions=digest(dest),
            checkpoint=digest(file),
            bytes=file.stat().st_size,
            encoder_bytes=0
            if v == "trajectory"
            else (
                Path(torch.hub.get_dir())
                / "checkpoints"
                / "efficientnet_b0_rwightman-7f5810bc.pth"
            )
            .stat()
            .st_size,
        )
    except Exception as e:
        info.update(status="failed", reason=type(e).__name__ + " " + str(e)[:120])
        raise
    finally:
        info["seconds"] = time.monotonic() - start
        log.write_text(json.dumps(info, indent=2))


if __name__ == "__main__":
    random.seed(42)
    torch.manual_seed(42)
    np.random.seed(42)
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    completed = {}
    for file in sorted(Path("experiments").glob("*/run.json")):
        m = json.loads(file.read_text())
        if m.get("status") == "completed" and m.get("config") == cfg:
            completed[m["task"], m["variant"]] = m
    for key in [("tap", "nested22"), ("sst", "rss+pressure"), ("dst", "rss+pressure")]:
        if key not in completed:
            raise RuntimeError("Missing baseline")
    for v in ["trajectory", "raster", "hybrid"]:
        train(v, completed["sst", "rss+pressure"])
