"""labels CSV columns: video,subject_id,score (0-4, e.g. PD4T). Scores 3-4 are merged to '3+' (very few severe samples)."""
import argparse, json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np, pandas as pd, joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import cohen_kappa_score, mean_absolute_error, accuracy_score
from preprocessing.extract_landmarks import video_to_frames
from features.tapping import analyze, FEATURE_NAMES
from evaluation.metrics import binary_report
from utils.common import TAP_MODEL, TAP_META, ROOT
ap = argparse.ArgumentParser(); ap.add_argument("--labels", required=True); ap.add_argument("--video_root", default="."); a = ap.parse_args()
df = pd.read_csv(a.labels); X, y, g, rule = [], [], [], []
for r in df.itertuples():
    try: res = analyze(video_to_frames(Path(a.video_root) / r.video))
    except Exception as e: print("skip", r.video, e); continue
    X.append([res["features_ml"][k] for k in FEATURE_NAMES]); y.append(min(int(r.score), 3)); g.append(r.subject_id); rule.append(min(res["rule_score"], 3))
X, y, g, rule = map(np.array, (X, y, g, rule))
oof = np.zeros((len(y), 4)); mk = lambda: RandomForestClassifier(500, class_weight="balanced", min_samples_leaf=2, random_state=0)
for tr, te in StratifiedGroupKFold(5, shuffle=True, random_state=0).split(X, y, g):  # subject-grouped CV
    m = mk().fit(X[tr], y[tr])
    for j, c in enumerate(m.classes_): oof[te, c] = m.predict_proba(X[te])[:, j]
pred = oof.argmax(1); lik = 1 - oof[:, 0]
rep = {"cv": "5-fold subject-grouped", "n_videos": int(len(y)), "accuracy": accuracy_score(y, pred),
       "within_1": float((abs(y - pred) <= 1).mean()), "mae": mean_absolute_error(y, pred),
       "qwk": cohen_kappa_score(y, pred, weights="quadratic"), "pd_vs_normal(score>=1)": binary_report((y >= 1).astype(int), lik),
       "rule_based_qwk_vs_rater": cohen_kappa_score(y, rule, weights="quadratic"),
       "class_counts": {int(k): int((y == k).sum()) for k in set(y)}}
joblib.dump(mk().fit(X, y), TAP_MODEL); TAP_META.write_text(json.dumps(rep, indent=2)); print(json.dumps(rep, indent=2))
