# Model Cards (Audited Living Engineering Specification)
## AI-Based Parkinson's Disease Motor Screening System (`parkinsons_ai`)

**Document Version:** 2.0.0  
**Status:** Methodologically Audited & Calibrated Specification  
**Architecture:** Tri-Modal Motor Screening Framework (Finger Tapping, Shape Drawing, Future Facial Motor)

---

## 1. Intended Use & Regulatory Boundaries

### 1.1 Intended Use
The models in this repository provide **quantitative screening assistance, kinematic feature extraction, and explainable motor pattern analysis** for academic researchers and clinical educators investigating Parkinsonian motor signs (bradykinesia, tremor, amplitude decrement, rhythm pauses, hypomimia).

### 1.2 Out-of-Scope & Prohibited Uses
- **NOT FOR MEDICAL DIAGNOSIS:** This software is not a certified medical device (FDA 510(k), CE-IVD, or SaMD).
- **NO PROBABILITY OF DISEASE PREVALENCE:** Model scores represent alignment with Parkinsonian kinematic patterns under controlled experimental tasks; they do not represent absolute lifetime disease probability.
- **NOT AN MDS-UPDRS REPLACEMENT:** Motor ratings reflect automated landmark estimates, not formal clinical ratings requiring physical tone manipulation.
- **NOT FOR DIFFERENTIAL DIAGNOSIS:** Cannot distinguish idiopathic Parkinson's disease from atypical parkinsonism (MSA, PSP), essential tremor, or drug-induced parkinsonism.

---

## 2. Model Card: Modality A — Finger Tapping Analysis

The finger tapping pipeline evaluates 17 standardized kinematic features (`features/tapping.py`) from 50 Hz resampled landmark time-series captured from video or live webcam. It decouples **Disease Screening** from **Motor Severity**:

### 2.1 Task 1: Binary PD Screening Classifier
- **Artifact Paths:** `models/tapping/screening_clf.joblib`, `models/tapping/calibrator.joblib`
- **Metadata Path:** `models/tapping/meta.json`
- **Model Architecture:** Scikit-Learn `GradientBoostingClassifier` (`n_estimators=80, max_depth=3, lr=0.03, subsample=0.8`)
- **Calibration Method:** Platt scaling (Sigmoid Logistic Regression fit on out-of-fold predictions)
- **Target Formulation:** $0 = \text{Healthy Control}$, $1 = \text{Parkinson's Disease}$ (True clinical cohort diagnosis)
- **Cohort Distribution:** HUBU-FIS_FT benchmark ($N=234$ recordings across 118 human participants: 43 Controls / 85 videos, 75 PD Patients / 149 videos)
- **Split Scheme:** 5-fold `StratifiedGroupKFold` strictly grouped on `subject_id` (zero participant-level leakage)
- **Measured Metrics (5-Fold Participant-Isolated CV):**
  - **ROC-AUC:** `0.7360`
  - **PR-AUC:** `0.8379`
  - **Brier Score (Raw):** `0.1992` $\to$ **Calibrated:** `0.1988`
  - **Default Operating Point (0.50):**
    - Sensitivity (Recall): `89.93%` (134 / 149 true positive recordings)
    - Specificity: `43.53%` (37 / 85 true negative recordings)
    - Balanced Accuracy: `66.73%`
    - Precision (PPV): `73.63%`
    - Negative Predictive Value (NPV): `71.15%`
    - F1-Score: `0.8097`
- **Validated Operating Thresholds:**
  - `Low-Risk Pattern`: Score $< 0.45$ (Sensitivity $> 93.3\%$, high-sensitivity screening catch)
  - `Indeterminate / Borderline`: $0.45 \le \text{Score} < 0.65$
  - `Elevated Risk Pattern`: Score $\ge 0.65$ (PPV $\ge 75.2\%$, Specificity $\ge 60.0\%$)
- **Top Kinematic Features by Importance:**
  1. `amp_mean` (Mean movement aperture): `32.23%`
  2. `amp_cv` (Aperture coefficient of variation): `16.80%`
  3. `amp_max` (Peak opening aperture): `10.17%`
  4. `amp_min` (Minimum opening aperture): `8.67%`
  5. `iti_min` (Minimum inter-tap interval): `8.63%`
  6. `iti_cv` (Rhythm variability): `6.75%`

### 2.2 Task 2: MDS-UPDRS Item 3.4 Motor Severity Model
- **Artifact Path:** `models/tapping/severity_rf.joblib` (also aliased as `models/tapping/rf.joblib` for backward compatibility)
- **Model Architecture:** Balanced `RandomForestClassifier` (`n_estimators=300, max_depth=5, min_samples_leaf=3`)
- **Target Formulation:** MDS-UPDRS Item 3.4 Finger Tapping Rating ($\{0, 1, 2, 3\}$ where 0=Normal, 1=Slight, 2=Mild, 3=Moderate/Severe)
- **Measured Ordinal Metrics (5-Fold Subject-Isolated CV):**
  - **Within-1 Rating Accuracy:** `93.59%` (predictions fall within $\pm 1$ of neurologist ground truth)
  - **Quadratic Weighted Kappa (QWK):** `0.6665` (substantial inter-rater agreement)
  - **Mean Absolute Error (MAE):** `0.4829` rating units
  - **Exact Multi-Class Accuracy:** `58.12%`

---

## 3. Model Card: Modality B — Shape Drawing Classifier

### 3.1 Model Details
- **Artifact Paths:** `models/drawing/effnet_b0.pt`, `models/drawing/calibrator.joblib`
- **Metadata Path:** `models/drawing/meta.json`
- **Model Architecture:** PyTorch `torchvision.models.efficientnet_b0` fine-tuned with binary classification head `Linear(1280, 1)`
- **Explainability:** Grad-CAM visual attention heatmaps on layer `features[-1]`
- **Target Formulation:** $0 = \text{Control}$, $1 = \text{Parkinson's Disease}$ (Spiral and Wave drawings)
- **Split Scheme:** 5-fold `StratifiedGroupKFold` on participant IDs (Train: 19 subjects / 150 images, Val: 5 subjects / 30 images, Test: 4 subjects / 24 images; zero patient overlap)

### 3.2 Preprocessing Standardization
Inference and training pipelines share an identical single-source transformation:
1. Grayscale conversion $\to$ Gaussian blur ($5 \times 5$).
2. Median blur ($51 \times 51$) illumination division (`cv2.divide`).
3. Active stroke bounding box crop with 10 px padding.
4. Square white padding preserving aspect ratio.
5. $224 \times 224$ bicubic resize $\to$ 3-channel replication $\to$ ImageNet normalization.

### 3.3 Calibration & Measured Performance
- **Validation ROC-AUC:** `0.9306` (93.06%)
- **Held-Out Test Brier Score (Raw):** `0.2944` $\to$ **Platt Calibrated:** `0.2337` (20.6% error reduction on unseen patients)
- **Held-Out Test Specificity:** `100.0%` (0 false positives on independent test participants)
- **Visual Irregularity Index:** The heuristic mapping $\min(4, \lfloor p / 0.2 \rfloor)$ is isolated strictly as a **non-clinical visual UI index** (`non_clinical_index: true`) and does not influence diagnostic reporting or multimodal fusion.
- **Grad-CAM Interpretation:** Labeled strictly as *"Regions contributing strongly to the model prediction"* rather than claiming direct proof of micro-tremor or dysgraphia.

---

## 4. Multimodal Late Fusion Engine (`inference/fusion.py`)

### 4.1 Bilateral Hand Integration
Unilateral motor onset is a cardinal clinical feature of Parkinson's disease. Tapping representation explicitly extracts:
- `tap_max = max(left, right)` (captures worst-hand presentation)
- `tap_mean = mean(left, right)` (captures bilateral systemic deficit)
- `tap_min = min(left, right)` (contralateral reserve)
- `tap_asymmetry = abs(left - right)` (lateralization disparity)
- Composite tapping score: $s_{\text{tap}} = 0.55 \cdot \text{tap\_max} + 0.35 \cdot \text{tap\_mean} + 0.10 \cdot \text{tap\_asymmetry}$ (when both hands tested).

### 4.2 Matched Multimodal Rule (Zero Artificial Pairing)
- **Critical Medical ML Rule:** Zero matched human participants exist between `HUBU-FIS_FT` (118 subjects) and `archive` drawings (28 subjects).
- **Prohibition:** Artificial cross-pairing of unrelated tapping and drawing patients to train a "fake" learned fusion model is strictly prohibited.
- **Architecture:** The system deploys an uncertainty-weighted late fusion baseline combining calibrated modality probabilities, and transparently flags learned regression fusion as `"Pending matched multimodal cohort dataset"`.

### 4.3 Missing Modalities & Reporting Transparency
- Explicitly declares `available_modalities` and `missing_modalities`.
- Explicitly labels `assessment_type` (e.g. *"Single-Modality Finger Tapping Screening"* vs *"Bimodal Motor Screening"*).
- Prohibits claiming multimodal confidence when only a single modality was completed.

### 4.4 Operating Decision Boundaries
Validated three-tier operating boundaries:
- **Low-Risk Pattern:** Score $< 0.45$
- **Indeterminate / Borderline Pattern:** $0.45 \le \text{Score} < 0.62$
- **Elevated PD-Associated Pattern:** Score $\ge 0.62$

---

## 5. Quality Control (QC) Gates (`preprocessing/quality_control.py`)

Prohibits confident predictions from corrupted, truncated, or invalid inputs:
- **Tapping QC:** Requires $\ge 20$ frames, duration $\ge 1.2$ s, $\ge 3$ valid taps, physiological rate ($0.2 \le \text{rate} \le 10.0$ Hz), detectable amplitude ($> 0.04$).
- **Drawing QC:** Requires valid PNG/JPEG decode, min dimension $64 \times 64$, contrast range $\ge 20$, and active stroke pixel count $\ge 50$.
- **Rejection Behavior:** Returns `HTTP 422` with actionable message: *"Assessment quality insufficient. Please repeat the test."*

---

## 6. Future Modality C — Facial Motor Interface (`inference/facial.py`)

- **Standardized Schema:** `FacialModalityContract` defines `available`, `raw_score`, `calibrated_score`, `quality`, and `features`.
- **Target:** MDS-UPDRS Item 3.2 (Hypomimia).
- **Status:** Interface active and tested in fusion; model weights marked pending validated clinical facial video dataset.
