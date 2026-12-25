"""Independent motor task experiments. Run from project root."""

import argparse
import hashlib
import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn import metrics as m
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

cfg = json.loads(Path(__file__).with_name("experiment.json").read_text())
seed = cfg["seed"]


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def split(y, g):
    if pd.isna(g).any() or any(not str(x).strip() for x in g):
        raise ValueError("Missing subject")
    folds = [
        te
        for _, te in StratifiedGroupKFold(
            cfg["folds"], shuffle=True, random_state=seed
        ).split(g, y, g)
    ]
    parts = [np.concatenate(folds[2:]), folds[1], folds[0]]
    if sum(len(set(g[i])) for i in parts) != len(set(g)):
        raise ValueError("Overlap")
    if any(len(set(y[i])) < 2 for i in parts):
        raise ValueError("Single class split")
    return parts


def interval(g, values):
    rng = np.random.default_rng(seed)
    blocks = [np.flatnonzero(g == k) for k in np.unique(g)]
    return np.quantile(
        [
            values[
                np.concatenate(
                    [blocks[j] for j in rng.integers(len(blocks), size=len(blocks))]
                )
            ].mean()
            for _ in range(cfg["bootstrap"])
        ],
        [0.025, 0.975],
    ).tolist()


def binary(y, p, g):
    z = p >= 0.5
    tn, fp, fn, tp = m.confusion_matrix(y, z).ravel()
    return dict(
        accuracy=m.accuracy_score(y, z),
        accuracy_ci=interval(g, y == z),
        precision=m.precision_score(y, z, zero_division=0),
        sensitivity=m.recall_score(y, z),
        specificity=tn / (tn + fp),
        f1=m.f1_score(y, z),
        roc_auc=m.roc_auc_score(y, p),
        average_precision=m.average_precision_score(y, p),
        pr_auc=m.auc(*m.precision_recall_curve(y, p)[:2][::-1]),
        brier=m.brier_score_loss(y, p),
        matrix=m.confusion_matrix(y, z).tolist(),
        confident_errors=int(((z != y) & (abs(p - 0.5) > 0.4)).sum()),
    )


def ordinal(y, z, g):
    return dict(
        mae=m.mean_absolute_error(y, z),
        mae_ci=interval(g, abs(y - z)),
        qwk=m.cohen_kappa_score(y, z, weights="quadratic"),
        matrix=m.confusion_matrix(y, z).tolist(),
    )


def linear():
    return make_pipeline(
        StandardScaler(), LogisticRegression(class_weight="balanced", random_state=seed)
    )


def images(df):
    import cv2

    from inference.drawing import preprocess

    if len({digest(p) for p in df.path}) != len(df):
        raise ValueError("Duplicate image")
    return np.stack(
        [
            cv2.resize(
                preprocess(cv2.imread(p)), (12, 12), interpolation=cv2.INTER_AREA
            ).flatten()
            for p in df.path
        ]
    )


def run(path, drawing=False, track=False):
    from xgboost import XGBClassifier

    df = pd.read_csv(path)
    g = df.subject_id.to_numpy()
    if drawing:
        if df.groupby("subject_id").label.nunique().max() > 1:
            raise ValueError("Conflicting labels")
        X = images(df)
        y = df.label.to_numpy()
    else:
        if df.video.duplicated().any() or not df.status.eq("ok").all():
            raise ValueError("Check input")
        X = df.filter(regex="^ml_").to_numpy()
        scores = df.score.to_numpy()
        y = (scores > 0).astype(int)
    if not np.isfinite(X).all() or set(y) != {0, 1}:
        raise ValueError("Invalid table")
    tr, va, te = split(y, g)
    name = "drawing" if drawing else "tapping"
    out = Path("runs") / name
    out.mkdir(exist_ok=True, parents=True)
    result = {}
    meta = dict(
        config=cfg,
        sha256=digest(path),
        target="archive label" if drawing else "motor item > 0",
        subjects=[len(set(g[i])) for i in (tr, va, te)],
        results=result,
    )
    if not drawing:
        result["Rule"] = ordinal(scores[te], df.rule_score.to_numpy()[te], g[te])
        cumulative = []
        for k in range(int(scores[tr].max())):
            estimator = linear().fit(X[tr], scores[tr] > k)
            cumulative.append(estimator.predict_proba(X[te])[:, 1])
        result["Cumulative logit"] = ordinal(
            scores[te], np.rint(np.sum(cumulative, axis=0)), g[te]
        )
    models = {
        "Logistic": (linear(), {"logisticregression__C": [0.1, 1, 10]}),
        "Forest": (
            RandomForestClassifier(
                n_estimators=cfg["trees"], class_weight="balanced", random_state=seed
            ),
            {"max_depth": [4, None]},
        ),
        "XGBoost": (
            XGBClassifier(
                n_jobs=2,
                n_estimators=cfg["trees"],
                random_state=seed,
                scale_pos_weight=float((y[tr] == 0).sum() / y[tr].sum()),
            ),
            {"max_depth": [2, 4]},
        ),
    }
    if not drawing:
        models["Timing only"] = (linear(), {"logisticregression__C": [0.1, 1]})
    for key, (model, grid) in models.items():
        x = df[["ml_rate", "ml_iti_cv"]].to_numpy() if key == "Timing only" else X
        search = GridSearchCV(
            model,
            grid,
            scoring="roc_auc",
            cv=StratifiedGroupKFold(3, shuffle=True, random_state=seed),
        ).fit(x[tr], y[tr], groups=g[tr])
        best = search.best_estimator_

        def raw(i):
            return best.predict_proba(x[i])[:, 1, None]

        cal = LogisticRegression(C=10).fit(raw(va), y[va])
        start = time.perf_counter()
        pred = cal.predict_proba(raw(te))[:, 1]
        latency = 1000 * (time.perf_counter() - start) / len(te)
        file = out / (key + ".joblib")
        joblib.dump((best, cal), file)
        result[key] = dict(
            **binary(y[te], pred, g[te]),
            cv_auc=search.best_score_,
            params=search.best_params_,
            batch_ms_per_row=latency,
            artifact=digest(file),
        )
        if key == "Forest" and not drawing:
            result[key]["importance"] = dict(
                zip(df.filter(regex="^ml_").columns, best.feature_importances_)
            )
        if key == "XGBoost" and not drawing:
            from xgboost import DMatrix

            matrix = DMatrix(x[te])
            contributions = best.get_booster().predict(matrix, pred_contribs=True)
            margins = best.get_booster().predict(matrix, output_margin=True)
            np.testing.assert_allclose(contributions.sum(1), margins, atol=1e-5)
            result[key]["mean_abs_shap"] = dict(
                zip(
                    df.filter(regex="^ml_").columns,
                    np.abs(contributions[:, :-1]).mean(0).tolist(),
                )
            )
            np.save(out / "individual_shap.npy", contributions)
        if track:
            import mlflow

            with mlflow.start_run(run_name=name + " " + key):
                mlflow.log_params(
                    {**cfg, **search.best_params_, "dataset": digest(path)}
                )
                mlflow.log_metrics(
                    {k: v for k, v in result[key].items() if isinstance(v, float)}
                )
                mlflow.log_artifact(str(file))
    (out / "metrics.json").write_text(json.dumps(meta, indent=2, allow_nan=False))
    print(
        name,
        meta["subjects"],
        [(k, v.get("accuracy", v.get("mae"))) for k, v in result.items()],
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--drawing", action="store_true")
    parser.add_argument("--track", action="store_true")
    parser.add_argument("--manifest")
    a = parser.parse_args()
    run(
        a.manifest
        or (
            "data/processed/drawing_manifest.csv"
            if a.drawing
            else "data/processed/hubu_features.csv"
        ),
        a.drawing,
        a.track,
    )
