# AI-Based Parkinson's Disease Motor Screening System (research / educational only)

> This system is developed for academic research and educational screening purposes. It is not a medical diagnostic device and should not be used as a substitute for assessment by a qualified healthcare professional.

## Setup
```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt                          # use Python 3.10/3.11 for mediapipe
python -m pytest -q tests                                # detector + API tests (synthetic signals)
```

## Run the dashboard
```bash
uvicorn dashboard.api:app --reload      # open http://127.0.0.1:8000  (camera needs localhost or https)
```
Until models are trained the dashboard shows **"model not trained"**; no accuracy or probability is ever invented.
The tapping rule-based score (0-4) works immediately; the ML score/likelihood, drawing prediction, Grad-CAM and combined result appear once models exist.

## Train the drawing model (needs HandPD / NewHandPD from UNESP)
Arrange spiral images as `<root>/healthy/*.jpg` and `<root>/patient/*.jpg`, then:
```bash
python preprocessing/import_dataset.py --root data/raw/handpd --prefix handpd --task spiral
python training/train_drawing.py --epochs 25
```
CHECK the printed subject counts against the dataset's own documentation (one person must equal one subject_id). The script
splits by subject (train/val/test), asserts zero overlap, picks the threshold on validation, and writes real metrics
(image- and subject-level) to `models/drawing/meta.json`.

## Train the tapping model (needs PD4T videos + labels)
`labels.csv` columns: `video,subject_id,score` (0-4; 3-4 merged because severe samples are very rare).
```bash
python training/train_tapping.py --labels labels.csv --video_root data/raw/pd4t
```
Reports subject-grouped 5-fold CV: accuracy, within-1, MAE, QWK, PD-vs-normal metrics, and rule-based vs rater agreement.

## Engineering Documentation Suite

Complete, professional software and machine learning engineering documentation is maintained under [`docs/`](docs/README.md):

### System & Architecture Specifications
- **[Software Requirements Specification (SRS.md)](docs/SRS.md):** Functional & non-functional requirements, regulatory boundaries, acceptance criteria.
- **[System Architecture Specification (Architecture.md)](docs/Architecture.md):** Edge-backend topology, component decomposition, data flows, latency budgets.
- **[User Experience & Interface Design (design.md)](docs/design.md):** UI tokens, canvas caliper mechanics, camera preview, planned facial UI.
- **[Development Guidelines (DEVELOPMENT_GUIDELINES.md)](docs/DEVELOPMENT_GUIDELINES.md):** Development lifecycle, zero-leakage splitting, coding standards.
- **[Implementation Plan & Roadmap (IMPLEMENTATION_PLAN.md)](docs/IMPLEMENTATION_PLAN.md):** Completed phases (1-4) and future ML phases (5-15).
- **[Project Progress Tracker (PROGRESS.md)](docs/PROGRESS.md):** Component-level audit, uninflated status dashboard, next tasks.
- **[Architecture Decision Records (decision.md)](docs/decision.md):** Technical decision logs (DEC-001 through DEC-006).
- **[Technology Stack Audit (tech.md)](docs/tech.md):** Implemented vs planned/candidate ML frameworks and versions.
- **[System & Modality Flowcharts (flow.md)](docs/flow.md):** End-to-end ASCII flows for Tapping, Drawing, Facial, Fusion, and Training.

### Machine Learning & Data Specifications
- **[Machine Learning Subsystem Architecture (ML_ARCHITECTURE.md)](docs/ML_ARCHITECTURE.md):** Tapping RF, Drawing EfficientNet, Facial models, and Fusion networks.
- **[Dataset Specification (DATASET_SPECIFICATION.md)](docs/DATASET_SPECIFICATION.md):** Data schemas, subject tracking, augmentation, leakage prevention.
- **[Model Training & Ablation Plan (MODEL_TRAINING_PLAN.md)](docs/MODEL_TRAINING_PLAN.md):** Training protocols, QWK/ROC-AUC metrics, 7-experiment ablation matrix.
- **[Model Cards Living Specification (MODEL_CARD.md)](docs/MODEL_CARD.md):** Model purposes, inputs/outputs, intended use, honest unmeasured metrics.
- **[External Dataset Guide (DATASETS.md)](docs/DATASETS.md):** Dataset sources and acquisition guides for HandPD, Kaggle, and PD4T.

## Design notes
- Tapping: Browser MediaPipe -> 21 3D landmarks -> real-time metric thumb-index distance (in cm) with on-canvas caliper overlay -> server re-detects taps (single source of truth, same code as training).
- Signal = thumb-tip/index-tip distance / hand size; taps = prominent peaks; exactly 10 are kept for ML scoring.
- Scores are project-defined ("AI Finger Tapping Motor Score", "AI Drawing Motor Score"), NOT MDS-UPDRS.
- Drawing score maps the calibrated-probability band to 0-4 (project-defined). Triangle/square: no public data -> no trained prediction.
- Fusion: Late fusion of calibrated probabilities with missing-modality tolerance; planned expansion to tri-modal intermediate embedding fusion.
- Rule thresholds in `features/tapping.py` are heuristics; tune/validate before relying on them.

## Known gaps
Drawing/tapping training not run here (needs your datasets); facial expression capture and model pipeline planned; SHAP and Grad-CAM++ not included (Grad-CAM only); no persistent database/PDF report.
