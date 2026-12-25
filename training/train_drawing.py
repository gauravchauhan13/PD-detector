"""Fine-tune ImageNet networks with group-disjoint training, validation and test sets."""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import cv2
import numpy as np
import pandas as pd
import torch
import torchvision
from sklearn.model_selection import StratifiedGroupKFold
from torch.utils.data import DataLoader, Dataset

from evaluation.metrics import binary_report, youden_threshold
from inference.drawing import MEAN, STD, preprocess
from training.compare import binary, digest
from utils.common import ROOT


class DS(Dataset):
    def __init__(s, df, train):
        s.df, s.train = df.reset_index(drop=True), train

    def __len__(s):
        return len(s.df)

    def __getitem__(s, i):
        r = s.df.iloc[i]
        g = preprocess(cv2.imread(r.path))
        if s.train:
            M = cv2.getRotationMatrix2D(
                (112, 112), np.random.uniform(-15, 15), np.random.uniform(0.9, 1.1)
            )
            g = cv2.warpAffine(g, M, (224, 224), borderValue=255)
            if np.random.rand() < 0.5:
                g = cv2.flip(g, 1)
        x = (np.stack([g] * 3, -1) / 255.0 - MEAN) / STD
        return torch.tensor(x.transpose(2, 0, 1), dtype=torch.float32), torch.tensor(
            float(r.label)
        )


def split(df, seed):
    sgkf = StratifiedGroupKFold(5, shuffle=True, random_state=seed)
    folds = list(sgkf.split(df, df.label, df.subject_id))
    te, va = folds[0][1], folds[1][1]
    sp = df.copy()
    sp["split"] = "train"
    sp.loc[sp.index[va], "split"] = "val"
    sp.loc[sp.index[te], "split"] = "test"
    assert not (
        set(sp[sp.split == "train"].subject_id)
        & set(sp[sp.split != "train"].subject_id)
    ), "LEAKAGE"
    assert not (
        set(sp[sp.split == "val"].subject_id) & set(sp[sp.split == "test"].subject_id)
    ), "LEAKAGE"
    return sp


def predict(m, loader, dev):
    m.eval()
    P, Y = [], []
    with torch.no_grad():
        for x, y in loader:
            P += torch.sigmoid(m(x.to(dev)).squeeze(1)).cpu().tolist()
            Y += y.tolist()
    return np.array(Y), np.array(P)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default="data/processed/drawing_manifest.csv")
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument(
        "--arch",
        choices=["efficientnet_b0", "resnet18", "mobilenet_v3_small"],
        default="efficientnet_b0",
    )
    a = ap.parse_args()
    torch.set_num_threads(4)
    folder = ROOT / "runs" / a.arch
    DRAW_MODEL = folder / "best.pt"
    DRAW_META = folder / "metrics.json"
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    (ROOT / "data/splits").mkdir(parents=True, exist_ok=True)
    DRAW_MODEL.parent.mkdir(parents=True, exist_ok=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    df = pd.read_csv(ROOT / a.manifest)
    if (
        df.subject_id.isna().any()
        or df.groupby("subject_id").label.nunique().max() > 1
        or df.path.map(digest).duplicated().any()
    ):
        raise ValueError("Check identities and duplicate images")
    sp = split(df, a.seed)
    sp.to_csv(folder / "split.csv", index=False)
    L = {
        k: DataLoader(
            DS(sp[sp.split == k], k == "train"), batch_size=16, shuffle=k == "train"
        )
        for k in ("train", "val", "test")
    }
    m = torchvision.models.get_model(a.arch, weights="DEFAULT")
    if a.arch == "resnet18":
        m.fc = torch.nn.Linear(m.fc.in_features, 1)
        head = m.fc
    else:
        m.classifier[-1] = torch.nn.Linear(m.classifier[-1].in_features, 1)
        head = m.classifier
    m.to(dev)
    pos = (sp[sp.split == "train"].label == 1).mean()
    lossf = torch.nn.BCEWithLogitsLoss(
        pos_weight=torch.tensor((1 - pos) / pos, device=dev)
    )
    best, bad = -1, 0
    for ep in range(a.epochs):
        m.requires_grad_(ep >= 5)
        head.requires_grad_(True)  # warm-up head, then fine-tune
        if ep in (0, 5):
            opt = torch.optim.AdamW(
                [p for p in m.parameters() if p.requires_grad],
                lr=1e-3 if ep < 5 else 1e-4,
                weight_decay=1e-2,
            )
        m.train()
        for x, y in L["train"]:
            opt.zero_grad()
            lossf(m(x.to(dev)).squeeze(1), y.to(dev)).backward()
            opt.step()
        yv, pv = predict(m, L["val"], dev)
        auc = binary_report(yv, pv)["roc_auc"] or 0
        print(f"epoch {ep + 1} val_auc={auc:.3f}")
        if auc > best:
            best, bad = auc, 0
            torch.save(m.state_dict(), DRAW_MODEL)
        else:
            bad += 1
            if bad >= 8:
                break
    m.load_state_dict(torch.load(DRAW_MODEL, map_location=dev))
    yv, pv = predict(m, L["val"], dev)
    thr = youden_threshold(yv, pv)
    yt, pt = predict(m, L["test"], dev)
    t = sp[sp.split == "test"].reset_index(drop=True)
    t["p"] = pt  # subject-level (mean prob per person)
    sub = t.groupby("subject_id").agg(y=("label", "first"), p=("p", "mean"))
    meta = {
        "model": a.arch,
        "epochs_run": ep + 1,
        "artifact": digest(DRAW_MODEL),
        "dataset": digest(ROOT / a.manifest),
        "fixed_threshold": binary(t.label.to_numpy(), pt, t.subject_id.to_numpy()),
        "seed": a.seed,
        "val_threshold": thr,
        "val_auc": best,
        "test_image_level": binary_report(yt, pt, thr),
        "test_subject_level": binary_report(sub.y, sub.p, thr),
        "split_counts": {k: int(sp[sp.split == k].subject_id.nunique()) for k in L},
    }
    DRAW_META.write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
