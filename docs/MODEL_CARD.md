# Model Cards (Living Specification)
## AI-Based Parkinson's Disease Motor Screening System (`parkinsons_ai`)

**Document Version:** 1.1.0  
**Status:** Living Engineering Model Cards  
**Notice:** Modality A (Finger Tapping) is trained & validated on HUBU-FIS_FT ($N=234$). Modality B (Shape Drawing) is trained & validated on HandPD Spiral and Wave drawings ($N=144$). Modality C (Facial) is planned.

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
- **Model Name:** Finger Tapping Balanced Random Forest Kinematic Estimator
- **Artifact Path:** `models/tapping/rf.joblib`
- **Metadata Path:** `models/tapping/meta.json`
- **Version:** 1.0.0
- **Model Type:** Scikit-Learn `RandomForestClassifier` (`n_estimators=500`, `class_weight='balanced'`, `random_state=42`)
- **Training Cohort:** HUBU-FIS_FT dataset (234 standardized video recordings, 118 human participants, ground truth MDS-UPDRS Item 3.4 ratings 0–3 assessed by expert neurologists)
- **Feature Vector:** 17 kinematic features extracted from 50 Hz resampled landmark time-series (`features/tapping.py`)
- **Status:** `Trained & Validated (HUBU-FIS_FT Benchmark)`
- **Cross-Validation Scheme:** 5-fold `StratifiedGroupKFold` strictly grouped on participant IDs (118 unique subjects, guaranteed zero participant-level leakage)

### 2.2 Inputs & Outputs
- **Input:** $1 \times 17$ floating-point feature vector:
  `[n_taps, duration, rate, iti_mean, iti_min, iti_max, iti_cv, amp_mean, amp_max, amp_min, amp_cv, decrement_pct, amp_slope, interruptions, longest_pause, arrests, onset_tap]`
- **Output:**
  - `ml_score`: Integer rating in $\{0, 1, 2, 3\}$ (MDS-UPDRS Item 3.4 equivalent)
  - `likelihood`: Float $P(\text{score} \ge 1) = 1 - P(\text{score} = 0) \in [0.0, 1.0]$

### 2.3 Measured Performance Metrics (5-Fold Participant-Isolated CV)
- **Within-1 Rating Accuracy:** `91.45%` (predictions fall within $\pm 1$ of neurologist ground truth)
- **Quadratic Weighted Kappa (QWK):** `0.6344` (substantial agreement; vs heuristic rule baseline of `0.0517`)
- **Mean Absolute Error (MAE):** `0.4872` rating units
- **Overall Multi-Class Exact Accuracy:** `59.83%` (across 4 imbalanced ordinal classes)
- **Binary Screening Performance ($P(\text{score} \ge 1) \ge 0.50$):**
  - Screening ROC-AUC: `0.8665` (86.65%)
  - Sensitivity / Recall: `89.57%` (146 / 163 true positives)
  - Specificity: `61.97%` (44 / 71 true controls)
  - Precision: `84.39%`
  - F1-Score: `0.8690`
- **Top Kinematic Features by Gini Importance:**
  1. `amp_mean` (Mean tap amplitude): `13.69%`
  2. `amp_min` (Minimum amplitude): `12.91%`
  3. `amp_cv` (Amplitude coefficient of variation): `9.73%`
  4. `amp_max` (Maximum opening amplitude): `9.50%`
  5. `duration` (Total tapping sequence duration): `7.12%`
  6. `rate` (Tapping frequency in Hz): `6.85%`
  7. `longest_pause` (Max hesitation gap in seconds): `6.79%`
  8. `iti_mean` (Mean inter-tap interval): `6.73%`

### 2.4 Limitations & Known Failure Modes
- Dependent on stable webcam lighting and clear hand visibility; low-light motion blur can obscure finger tips.
- Heuristic does not measure muscle rigidity (requires physical passive manipulation by a clinician).

---

## 3. Model Card: Modality B — Shape Drawing Classifier

### 3.1 Model Details
- **Model Name:** Spiral & Wave Drawing Transfer Learning Classifier
- **Artifact Path:** `models/drawing/efficientnet_b0_drawing.pt` & `models/drawing/effnet_b0.pt`
- **Metadata Path:** `models/drawing/meta.json`
- **Version:** 1.0.0
- **Model Type:** PyTorch `torchvision.models.efficientnet_b0` fine-tuned with binary classification head `Linear(1280, 1)`
- **Explainability:** Grad-CAM visual attention heatmap generated from layer `features[-1]`
- **Status:** `Trained & Validated (HandPD Benchmark — Spiral & Wave)`
- **Dataset Partitioning:** 5-fold `StratifiedGroupKFold` on participant IDs (Train: 19 subjects, Val: 5 subjects, Test: 4 subjects; zero leakage)

### 3.2 Inputs & Outputs
- **Input:** Standardized tensor of shape $(1, 3, 224, 224)$ representing preprocessed spiral or wave drawings from uploaded images or interactive HTML5 canvas.
- **Output:**
  - `probability`: Calibrated float $p \in [0.0, 1.0]$
  - `score`: Project-defined score $\min(4, \lfloor p / 0.2 \rfloor) \in \{0, 1, 2, 3, 4\}$
  - `gradcam`: Base64-encoded PNG heatmap highlighting path irregularities.

### 3.3 Measured Performance Metrics (Held-Out Test Set)
- **Validation ROC-AUC:** `0.9306` (93.06%)
- **Optimal Decision Threshold (Youden J):** `0.6059`
- **Image-Level Test Set Performance ($N = 24$ images):**
  - ROC-AUC: `0.6597`
  - Precision: `100.0%` (0 false positives)
  - Specificity: `100.0%`
  - Accuracy: `62.5%`
- **Subject-Level Aggregated Test Performance ($N = 4$ independent patients):**
  - ROC-AUC: `0.7500` (75.0%)
  - Specificity: `100.0%`
  - Precision: `100.0%`
  - F1-Score: `0.6667`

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
