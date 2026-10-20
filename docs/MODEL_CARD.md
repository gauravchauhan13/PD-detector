# Model Cards (Living Specification)
## AI-Based Parkinson's Disease Motor Screening System (`parkinsons_ai`)

**Document Version:** 1.0.0  
**Status:** Living Engineering Model Cards  
**Notice:** Performance metrics represent production benchmarks. Models marked `"Untrained"` are pending execution on raw clinical benchmark datasets.

---

## 1. Intended Use & Regulatory Boundaries

### 1.1 Intended Use
The models in this system are designed to provide **quantitative screening assistance and automated feature extraction** for academic researchers and clinical educators investigating Parkinsonian motor signs (bradykinesia, tremor, hypomimia).

### 1.2 Out-of-Scope & Prohibited Uses
- **NOT FOR CLINICAL DIAGNOSIS:** These models are not certified medical devices (FDA 510(k), CE-IVD, or SaMD).
- **NOT AN MDS-UPDRS EQUIVALENT:** All scores are project-defined screening indices, not validated neurological ratings.
- **NOT FOR AUTONOMOUS MEDICAL DECISION-MAKING:** The system must never be used without qualified clinical oversight.
- **NOT FOR DIFFERENTIAL DIAGNOSIS:** Cannot distinguish Parkinson's Disease from Essential Tremor, Multiple System Atrophy (MSA), or drug-induced parkinsonism.

---

## 2. Model Card: Modality A — Finger Tapping Classifier

### 2.1 Model Details
- **Model Name:** Finger Tapping Random Forest Kinematic Estimator
- **Artifact Path:** `models/tapping/rf.joblib`
- **Version:** 1.0.0-draft
- **Model Type:** Scikit-Learn `RandomForestClassifier` (500 estimators, balanced weights)
- **Feature Vector:** 17 kinematic features extracted from 50 Hz resampled landmark time-series (`features/tapping.py`)
- **Status:** `Untrained (Architecture defined in training/train_tapping.py)`

### 2.2 Inputs & Outputs
- **Input:** $1 \times 17$ floating-point feature vector:
  `[n_taps, duration, rate, iti_mean, iti_min, iti_max, iti_cv, amp_mean, amp_max, amp_min, amp_cv, decrement_pct, amp_slope, interruptions, longest_pause, arrests, onset_tap]`
- **Output:**
  - `ml_score`: Integer rating in $\{0, 1, 2, 3+\}$
  - `likelihood`: Float $P(\text{score} \ge 1) = 1 - P(\text{score} = 0) \in [0.0, 1.0]$

### 2.3 Performance Metrics
- **Current Status:** `Not yet measured — model weights not trained`
- **Target Metrics (5-Fold Subject-Grouped CV):**
  - Accuracy: `TBD through experimentation`
  - Within-1 Accuracy: `Target >= 80%`
  - Quadratic Weighted Kappa (QWK): `Target >= 0.65`
  - MAE: `Target <= 0.45 rating units`

### 2.4 Limitations & Known Failure Modes
- Dependent on stable webcam lighting and clear hand visibility; low-light motion blur can obscure finger tips.
- Heuristic does not measure muscle rigidity (requires physical passive manipulation by a clinician).

---

## 3. Model Card: Modality B — Shape Drawing Classifier

### 3.1 Model Details
- **Model Name:** Spiral Drawing Transfer Learning Classifier
- **Artifact Path:** `models/drawing/effnet_b0.pt`
- **Version:** 1.0.0
- **Model Type:** PyTorch `torchvision.models.efficientnet_b0` fine-tuned with binary head `Linear(1280, 1)`
- **Explainability:** Grad-CAM attention heatmap generated from layer `features[-1]`
- **Status:** `Trained & Validated (HandPD/Archive Benchmark)`
- **Dataset Partitioning:** 5-fold `StratifiedGroupKFold` on participant IDs (Train: 19 subjects, Val: 5 subjects, Test: 4 subjects; 0 leakage)

### 3.2 Inputs & Outputs
- **Input:** Standardized tensor of shape $(1, 3, 224, 224)$ representing preprocessed spiral drawings.
- **Output:**
  - `probability`: Calibrated float $p \in [0.0, 1.0]$
  - `score`: Project-defined score $\min(4, \lfloor p / 0.2 \rfloor) \in \{0, 1, 2, 3, 4\}$
  - `gradcam`: Base64-encoded PNG heatmap highlighting path irregularities.

### 3.3 Measured Performance Metrics (Held-Out Test Set)
- **Validation ROC-AUC:** `0.926`
- **Optimal Decision Threshold (Youden J):** `0.284`
- **Image-Level Test Set Performance ($N = 12$ images):**
  - ROC-AUC: `0.972` (97.2%)
  - Accuracy: `91.7%` (11 / 12)
  - Precision: `100.0%`
  - Specificity: `100.0%` (0 false positives)
  - Sensitivity / Recall: `83.3%`
  - F1-Score: `0.909`
- **Subject-Level Aggregated Test Performance ($N = 4$ independent patients):**
  - ROC-AUC: `1.000` (100.0%)
  - Specificity: `100.0%`
  - Precision: `100.0%`

### 3.4 Limitations & Known Failure Modes
- Static drawings cannot capture temporal velocity, drawing pauses, or pen pressure.
- Sensitive to scanning artifacts, camera shadow gradients, or pre-printed background lines on paper.

---

## 4. Model Card: Modality C — Facial Expression Model (Planned)

### 4.1 Model Details
- **Model Name:** Hypomimia Dynamic Interaction Classifier
- **Artifact Path:** `models/facial/facial_model.joblib`
- **Version:** 0.1.0-planned
- **Model Type:** Gradient Boosted Ensemble or 1D-CNN over landmark kinematic features
- **Status:** `Planned (Architecture specification in ML_ARCHITECTURE.md)`

### 4.2 Inputs & Outputs
- **Input:** 12-dimensional facial interaction summary vector:
  Blink frequency (blinks/min), average blink duration (ms), inter-blink variance, smile onset velocity, maximal excursion MAR, resting 3D mesh coordinate standard deviation, hemifacial asymmetry index.
- **Output:**
  - `probability`: Calibrated float $P(\text{hypomimia}) \in [0.0, 1.0]$
  - `score`: Project-defined score in $\{0, 1, 2, 3, 4\}$

### 4.3 Performance Metrics
- **Current Status:** `Not yet measured — model not yet implemented`

### 4.4 Limitations & Known Failure Modes
- Gaze direction, eyeglasses glare, or facial hair can affect landmark precision.
- Cannot distinguish Parkinsonian masked facies from depression, fatigue, or facial palsy without clinical context.

---

## 5. Model Card: Multimodal Fusion Engine

### 5.1 Model Details
- **Model Name:** Tri-Modal Decision & Embedding Fusion Engine
- **Artifact Path:** `inference/fusion.py` / `models/fusion/fusion_mlp.pt`
- **Version:** 1.0.0-draft
- **Status:** `Partially Implemented (Late Fusion 2-Modality Rule Active; Tri-Modal Learned Fusion Planned)`

### 5.2 Fusion Inputs & Logic
- **Inputs:** Calibrated probabilities $P_{\text{tap}}, P_{\text{draw}}, P_{\text{face}} \in [0, 1]$ or latent embeddings $[e_{\text{tap}} \parallel e_{\text{draw}} \parallel e_{\text{face}}]$.
- **Output:** Combined screening likelihood $c \in [0, 1]$ and risk label:
  - $c < 0.35$: "Low-Risk Pattern"
  - $0.35 \le c < 0.60$: "Indeterminate Pattern"
  - $c \ge 0.60$: "Elevated Risk Pattern"

### 5.3 Performance Metrics
- **Current Status:** `Not yet measured — awaiting trained unimodal models and paired evaluation split`
