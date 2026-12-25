> **Historical prototype document.** For current NeuroTrace commands, model evidence and limitations, see the [project overview](../README.md). Earlier risk tiers and cross-task weighting are retired.

# Datasets (download yourself; they cannot be bundled)
| Dataset | Where | Use |
|---|---|---|
| HandPD / NewHandPD (spiral, meander) | https://wwwp.fc.unesp.br/~papa/pub/datasets/Handpd/ | main drawing set (has subject info in its CSVs) |
| Kaggle "Parkinson's Drawings" spiral/wave | search "Parkinson's Drawings" on kaggle.com | extra set; NO subject ids -> use --per_image and report leakage risk |
| PD4T (finger-tapping videos, MDS-UPDRS 0-4) | request from authors (check license) | tapping model |

Put files under `data/raw/<dataset>/` then, e.g.:
```
python preprocessing/import_dataset.py --root data/raw/handpd --prefix handpd --task spiral --regex "(\d+)"
python preprocessing/import_dataset.py --root data/raw/kaggle_spiral --prefix kaggle --task spiral --per_image --append
python training/train_drawing.py
```
Read the printed subject counts and compare with the dataset paper. Tapping: make labels.csv (video,subject_id,score) and run
`python training/train_tapping.py --labels labels.csv --video_root data/raw/pd4t`.
