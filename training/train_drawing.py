"""Fine-tune EfficientNet-B0 (ImageNet) on spiral images with SUBJECT-LEVEL train/val/test split."""
import argparse, json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np, pandas as pd, torch, torchvision, cv2
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import StratifiedGroupKFold
from inference.drawing import preprocess, MEAN, STD
from evaluation.metrics import binary_report, youden_threshold
from utils.common import DRAW_MODEL, DRAW_META, ROOT

class DS(Dataset):
    def __init__(s, df, train): s.df, s.train = df.reset_index(drop=True), train
    def __len__(s): return len(s.df)
    def __getitem__(s, i):
        r = s.df.iloc[i]; g = preprocess(cv2.imread(r.path))
        if s.train:
            M = cv2.getRotationMatrix2D((112, 112), np.random.uniform(-15, 15), np.random.uniform(.9, 1.1))
            g = cv2.warpAffine(g, M, (224, 224), borderValue=255)
            if np.random.rand() < .5: g = cv2.flip(g, 1)
        x = (np.stack([g] * 3, -1) / 255. - MEAN) / STD
        return torch.tensor(x.transpose(2, 0, 1), dtype=torch.float32), torch.tensor(float(r.label))

def split(df, seed):
    sgkf = StratifiedGroupKFold(5, shuffle=True, random_state=seed)
    folds = list(sgkf.split(df, df.label, df.subject_id))
    te, va = folds[0][1], folds[1][1]
    tr = np.setdiff1d(np.arange(len(df)), np.r_[te, va])
    sp = df.copy(); sp["split"] = "train"; sp.loc[sp.index[va], "split"] = "val"; sp.loc[sp.index[te], "split"] = "test"
    assert not (set(sp[sp.split == "train"].subject_id) & set(sp[sp.split != "train"].subject_id)), "LEAKAGE"
    assert not (set(sp[sp.split == "val"].subject_id) & set(sp[sp.split == "test"].subject_id)), "LEAKAGE"
    return sp

def predict(m, loader, dev):
    m.eval(); P, Y = [], []
    with torch.no_grad():
        for x, y in loader: P += torch.sigmoid(m(x.to(dev)).squeeze(1)).cpu().tolist(); Y += y.tolist()
    return np.array(Y), np.array(P)

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--manifest", default="data/processed/drawing_manifest.csv")
    ap.add_argument("--epochs", type=int, default=25); ap.add_argument("--seed", type=int, default=42); a = ap.parse_args()
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    (ROOT / "data/splits").mkdir(parents=True, exist_ok=True)
    DRAW_MODEL.parent.mkdir(parents=True, exist_ok=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    sp = split(pd.read_csv(ROOT / a.manifest), a.seed); sp.to_csv(ROOT / "data/splits/drawing_split.csv", index=False)
    L = {k: DataLoader(DS(sp[sp.split == k], k == "train"), batch_size=16, shuffle=k == "train") for k in ("train", "val", "test")}
    m = torchvision.models.efficientnet_b0(weights=torchvision.models.EfficientNet_B0_Weights.DEFAULT)
    m.classifier[1] = torch.nn.Linear(m.classifier[1].in_features, 1); m.to(dev)
    pos = (sp[sp.split == "train"].label == 1).mean()
    lossf = torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor((1 - pos) / pos, device=dev))
    best, bad = -1, 0
    for ep in range(a.epochs):
        for p in m.features.parameters(): p.requires_grad = ep >= 5      # warm-up head, then fine-tune
        opt = torch.optim.AdamW([p for p in m.parameters() if p.requires_grad], lr=1e-3 if ep < 5 else 1e-4, weight_decay=1e-2)
        m.train()
        for x, y in L["train"]:
            opt.zero_grad(); lossf(m(x.to(dev)).squeeze(1), y.to(dev)).backward(); opt.step()
        yv, pv = predict(m, L["val"], dev); auc = binary_report(yv, pv)["roc_auc"] or 0
        print(f"epoch {ep+1} val_auc={auc:.3f}")
        if auc > best: best, bad = auc, 0; torch.save(m.state_dict(), DRAW_MODEL)
        else:
            bad += 1
            if bad >= 8: break
    m.load_state_dict(torch.load(DRAW_MODEL, map_location=dev))
    yv, pv = predict(m, L["val"], dev); thr = youden_threshold(yv, pv)
    yt, pt = predict(m, L["test"], dev)
    t = sp[sp.split == "test"].reset_index(drop=True); t["p"] = pt   # subject-level (mean prob per person)
    sub = t.groupby("subject_id").agg(y=("label", "first"), p=("p", "mean"))
    meta = {"model": "EfficientNet-B0", "seed": a.seed, "val_threshold": thr, "val_auc": best,
            "test_image_level": binary_report(yt, pt, thr), "test_subject_level": binary_report(sub.y, sub.p, thr),
            "split_counts": {k: int(sp[sp.split == k].subject_id.nunique()) for k in L}}
    DRAW_META.write_text(json.dumps(meta, indent=2)); print(json.dumps(meta, indent=2))
main()
