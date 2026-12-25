# Experiment protocol

## Data and targets

- [HUBU-FIS finger tapping](https://zenodo.org/records/17738775) provides the source recordings. Observe the source license and local ethics requirements. For the reported experiment use data/processed/hubu_features.csv. To re-extract, download and expand the archive, remap the path column of a copy of data/processed/hubu_manifest.csv to the local videos, then run python -m preprocessing.extract_hubu_features --manifest PATH --out NEW.csv. Compare the schema and hash before drawing conclusions. The extraction code has evolved since the checked-in feature snapshot. The benchmark uses that snapshot, including its existing rule scores.
- The local archive contains 204 spiral and wave images. [Parkinson's Drawings](https://www.kaggle.com/datasets/kmader/parkinsons-drawings) is an acquisition lead. Exact archive lineage and person identifiers require independent verification. Provide a CSV with path, subject_id, label and dataset. Resolve local image paths and verify participant IDs across tasks and sessions before making subject-level claims. The exploratory snapshot uses 28 filename-derived groups. Per-file random IDs are unsuitable. The old split CSV is ignored. The experiment repartitions the combined archive, including files previously seen by older experiments. No external test cohort was used.
- [PD4T access instructions](https://github.com/Plrbear/PECoP/) describe the authors' request process. This dataset was not used. Participants have Parkinson's. A rating of zero means zero on that item and cannot supply a disease-negative class.

## Reproduction

Use an isolated Python 3.12 environment with requirements.txt. CPU works. ImageNet weights download on first training. Training writes only to runs for the commands below. Back up prior runs before repeating. For optional tracking install mlflow and append --track to either training.compare command. Set MLFLOW_TRACKING_URI to an approved store. Do not publish private artifacts. MLflow integration was not exercised locally.

```sh
python -m training.compare
python -m training.compare --drawing --manifest data/processed/drawing_manifest.csv
python -m training.train_drawing --arch resnet18 --epochs 8
python -m training.train_drawing --arch mobilenet_v3_small --epochs 8
python -m training.train_drawing --arch efficientnet_b0 --epochs 8
python -m evaluation.registry
python -m evaluation.explain
```

Use the same image manifest for all four image runs. The registry checks the reported artifact SHA-256 values, manifest digest and common seed before publishing. Digests detect accidental mismatch. Use only trusted local checkpoints. The example generator uses the archived EfficientNet and its preprocessing for Grad-CAM. This is a separate checkpoint from the three newly benchmarked CNNs. Its digest is recorded in examples.json. Individual test-set contributions remain local. Public contributions use generated idealized input vectors.

## Evaluation design

Seed 42. Five stratified group folds supply one fixed test fold, one validation fold and three training folds. The estimates are from one holdout, not a mean over five outer test folds. Feature models use three-fold grouped grid search inside training. Class weights address imbalance. A logistic mapping fitted to validation probabilities calibrates binary scores. The threshold is 0.5. CNNs use weighted binary cross-entropy, rotation, zoom and horizontal flips, five head warm-up epochs, then fine-tuning. Validation AUC selects the checkpoint. Patience is eight epochs, so early stopping cannot shorten this eight-epoch comparison. The published CNN table uses the same fixed threshold for all models and uncalibrated sigmoid outputs. CNNs do not run nested CV. Only tabular training logs to MLflow.

The ordinal baseline sums probabilities from separate binary logistic models for successive score thresholds, then rounds the sum. It does not enforce monotonicity. The timing ablation uses rate and interval CV alone. Bootstrap intervals resample whole test groups 500 times and report the 2.5th and 97.5th percentiles of recording-level accuracy or MAE. Four drawing groups make these intervals especially unstable. Confusion matrices use observed rows and predicted columns. Brier score, PR area, average precision and batch timing are included where available. Batch timing excludes preprocessing, loading and network overhead.

The studies do not establish diagnostic accuracy, the suitability of handheld or canvas inputs, or a treatment effect. No paired cohort supports fusion. Temporal models and ONNX export are deferred until there is sufficient independent validation and a measured deployment benefit.
