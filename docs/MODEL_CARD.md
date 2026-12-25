> **Historical prototype document.** For current NeuroTrace commands, model evidence and limitations, see the [project overview](../README.md). Earlier risk tiers and cross-task weighting are retired.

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

The finger tapping pipeline extracts 17 standardized kinematic features (`features/tapping.py`) from 50 Hz resampled landmark time-series, and feeds the **15 perspective-invariant features** (`SCREENING_FEATURE_NAMES`: excluding raw 2D `amp_mean`, `amp_max`, `amp_min` to prevent camera-framing domain shift) into both ML models:

### 2.1 Task 1: Binary Motor Screening Classifier
- **Artifact Paths:** `models/tapping/screening_clf.joblib` (`screening_clf_v2.joblib`), `models/tapping/calibrator.joblib` (`calibrator_v2.joblib`)
- **Metadata Path:** `models/tapping/meta.json` (retains `v1_baseline_archive`)
- **Model Architecture:** Scikit-Learn `ExtraTreesClassifier(n_estimators=300, max_depth=5, min_samples_leaf=3, class_weight="balanced")`
- **Calibration Method:** Identity (raw balanced ExtraTrees probabilities; outperformed unbalanced Platt, balanced Platt, and Temperature scaling on OOF ROC-AUC, PR-AUC, Brier, and Specificity)
- **Target Formulation:** $0 = \text{Normal Tapping (UPDRS 0)}$, $1 = \text{Impaired Motor Pattern (UPDRS } \ge 1\text{)}$
- **Cohort Distribution:** HUBU-FIS_FT benchmark ($N=234$ recordings across 118 human participants: 71 UPDRS=0 / 163 UPDRS$\ge$1; 85 CONTROL* / 149 ID*)
- **Split Scheme:** 5-fold `StratifiedGroupKFold` strictly grouped on `subject_id` (zero participant-level leakage)
- **Measured Metrics (5-Fold Participant-Isolated CV):**
  - **ROC-AUC:** `0.8144` (v1 baseline: `0.7360`)
  - **PR-AUC:** `0.9035` (v1 baseline: `0.8379`)
  - **Brier Score:** `0.1788` (v1 baseline: `0.1988`) | **ECE:** `0.1349`
  - **Operating Point `0.50`:**
    - Sensitivity (Recall): `72.39%`
    - Specificity: `81.69%` (FPR: `18.31%`; v1 baseline: `43.53%` Spec / `56.47%` FPR)
    - Balanced Accuracy: `77.04%` (v1 baseline: `66.73%`)
    - Accuracy: `75.21%`
  - **Operating Boundaries:**
    - `Low-Risk Pattern`: Score $< 0.45$ (`Sens = 76.1%`, `Spec = 66.2%`)
    - `Indeterminate / Borderline`: $0.45 \le \text{Score} < 0.60$
    - `Elevated Risk Pattern`: Score $\ge 0.60$ (`Spec = 90.1%`, `FPR = 9.9%`, `PPV = 93.3%`)
- **Top Features:** `iti_cv`, `amp_ratio`, `amp_cv`, `iti_max`, `longest_pause`, `decrement_pct`, `rate`

### 2.2 Task 2: MDS-UPDRS Item 3.4 Motor Severity Model
- **Artifact Path:** `models/tapping/severity_rf.joblib` (`severity_et_v2.joblib`, aliased at `rf.joblib`)
- **Model Architecture:** Balanced `ExtraTreesClassifier(n_estimators=300, max_depth=6, min_samples_leaf=3, class_weight="balanced")` on `SCREENING_FEATURE_NAMES` (15-D)
- **Target Formulation:** MDS-UPDRS Item 3.4 Finger Tapping Rating ($\{0, 1, 2, 3\}$)
- **Measured Ordinal Metrics (5-Fold Subject-Isolated CV):**
  - **Within-1 Rating Accuracy:** `87.61%`
  - **Quadratic Weighted Kappa (QWK):** `0.5023`
  - **Mean Absolute Error (MAE):** `0.6496` rating units
  - **Exact Multi-Class Accuracy:** `50.00%`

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
Inference and training pipelines share `inference/drawing.py:preprocess`:
1. Grayscale conversion $\to$ Gaussian blur ($5 \times 5$).
2. Median blur ($51 \times 51$) illumination division (`cv2.divide`).
3. Active stroke bounding box crop with 10 px padding.
4. Square white padding preserving aspect ratio $\to$ $224 \times 224$ resize (`INTER_AREA`).
5. Digital stroke-width (`med_r > 1.15`) and tone (`med_int < 85`) standardization (leaves scanned paper drawings unchanged).
6. 3-channel replication $\to$ ImageNet normalization.

### 3.3 Calibration & Measured Performance
- **Calibration Method:** Balanced Temperature Scaling (`T = 1.862922` fit on `val` split logits with zero intercept shift; replaces v1 unbalanced Platt `intercept = +1.3487`).
- **Validation ROC-AUC (`n=30`, 5 subjects):** `0.9306` (`Val Spec@0.60 = 100.0%`, `Val Sens@0.60 = 66.7%`).
- **Held-Out Test (`n=24`, 4 subjects):** ROC-AUC `0.6597` (image) / `0.7500` (subject); **Test Brier Score:** `0.2944` (raw) $\to$ `0.2650` (Temp-scaled); **Test Specificity at `0.50` / `0.60`:** `100.0%` (`0/12` false positives); **Test Sensitivity:** `25.0%` (`3/12`).
- **Browser Canvas Invariance:** Synthetic clean spirals & waves (`1.5–5.0 px`) score `0.1349–0.2284` (`Low` tier).
- **Visual Irregularity Index:** $\min(4, \lfloor p / 0.2 \rfloor)$ is strictly a **model-derived visualization index — non-clinical** (`non_clinical_index: true`).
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
Three-tier operating boundaries derived from tapping OOF CV and drawing validation operating tables:
- **Low-Risk Pattern:** Score $< 0.45$
- **Indeterminate / Borderline Pattern:** $0.45 \le \text{Score} < 0.60$
- **Elevated PD-Associated Pattern:** Score $\ge 0.60$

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
