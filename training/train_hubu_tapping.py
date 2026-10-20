"""Train Balanced Random Forest on HUBU-FIS_FT clinical kinematic features.
Implements 5-fold Stratified Group K-Fold cross-validation (strictly grouped by subject_id).
Saves trained model to models/tapping/rf.joblib and validation metadata to models/tapping/meta.json.
"""
import sys, json, argparse
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np, pandas as pd, joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import cohen_kappa_score, mean_absolute_error, accuracy_score, confusion_matrix
from features.tapping import FEATURE_NAMES
from evaluation.metrics import binary_report
from utils.common import TAP_MODEL, TAP_META, ROOT

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", default="data/processed/hubu_features.csv")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--n_trees", type=int, default=500)
    args = ap.parse_args()

    np.random.seed(args.seed)
    in_file = ROOT / args.features
    if not in_file.exists():
        raise SystemExit(f"Features file {in_file} does not exist. Run extraction first.")

    df = pd.read_csv(in_file)
    df = df[df["status"] == "ok"].reset_index(drop=True)
    print(f"Loaded {len(df)} valid records from {len(df['subject_id'].unique())} unique subjects.")

    feat_cols = [f"ml_{k}" for k in FEATURE_NAMES]
    X = df[feat_cols].values
    y = df["score"].values.astype(int)
    groups = df["subject_id"].values
    rule_scores = df["rule_score"].values.astype(int)

    n_classes = len(np.unique(y))
    oof_probs = np.zeros((len(y), n_classes))

    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=args.seed)
    fold_idx = 0

    print("\nRunning 5-fold subject-grouped cross-validation...")
    for tr, te in sgkf.split(X, y, groups):
        fold_idx += 1
        # Assert zero data leakage
        train_subjs = set(groups[tr])
        test_subjs = set(groups[te])
        assert train_subjs.isdisjoint(test_subjs), f"Leakage detected in fold {fold_idx}!"

        clf = RandomForestClassifier(
            n_estimators=args.n_trees,
            class_weight="balanced",
            min_samples_leaf=2,
            random_state=args.seed + fold_idx
        )
        clf.fit(X[tr], y[tr])
        oof_probs[te] = clf.predict_proba(X[te])

    oof_preds = oof_probs.argmax(axis=1)
    # Binary likelihood of motor signs (P(score >= 1))
    lik = 1.0 - oof_probs[:, 0]

    qwk = cohen_kappa_score(y, oof_preds, weights="quadratic")
    rule_qwk = cohen_kappa_score(y, np.clip(rule_scores, 0, 3), weights="quadratic")
    acc = accuracy_score(y, oof_preds)
    within_1 = float((np.abs(y - oof_preds) <= 1).mean())
    mae = mean_absolute_error(y, oof_preds)
    bin_report = binary_report((y >= 1).astype(int), lik)

    # Train final model on full dataset
    final_clf = RandomForestClassifier(
        n_estimators=args.n_trees,
        class_weight="balanced",
        min_samples_leaf=2,
        random_state=args.seed
    )
    final_clf.fit(X, y)

    importances = {name: float(round(imp, 4)) for name, imp in zip(FEATURE_NAMES, final_clf.feature_importances_)}
    sorted_importances = dict(sorted(importances.items(), key=lambda item: item[1], reverse=True))

    TAP_MODEL.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(final_clf, TAP_MODEL)

    meta = {
        "model": "Balanced Random Forest",
        "dataset": "HUBU-FIS_FT",
        "n_samples": int(len(y)),
        "n_subjects": int(len(set(groups))),
        "classes": [int(c) for c in final_clf.classes_],
        "cv_scheme": "5-fold Stratified Group K-Fold (participant-isolated)",
        "cv_accuracy": round(float(acc), 4),
        "cv_within_1_accuracy": round(float(within_1), 4),
        "cv_mae": round(float(mae), 4),
        "cv_quadratic_weighted_kappa": round(float(qwk), 4),
        "rule_based_qwk_vs_rater": round(float(rule_qwk), 4),
        "screening_pd_vs_normal": bin_report,
        "confusion_matrix": confusion_matrix(y, oof_preds).tolist(),
        "top_feature_importances": sorted_importances
    }

    TAP_META.write_text(json.dumps(meta, indent=2))
    print(f"\nSaved trained model to {TAP_MODEL}")
    print(f"Saved validation metadata to {TAP_META}")
    print("\nCross-Validation Summary:")
    print(json.dumps(meta, indent=2))

if __name__ == "__main__":
    main()
