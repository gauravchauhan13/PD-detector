> **Historical prototype document.** For current NeuroTrace commands, model evidence and limitations, see the [project overview](../README.md). Earlier risk tiers and cross-task weighting are retired.

# Model Training, Evaluation & Ablation Plan
## AI-Based Parkinson's Disease Motor Screening System (`parkinsons_ai`)

**Document Version:** 1.0.0  
**Status:** Living Engineering Plan  
**Empirical Principle:** Real Evaluation Metrics Only — Unmeasured Values Explicitly Designated `TBD`

---

## 1. Evaluation Metrics Framework

Because clinical screening data is subject to class imbalance, accuracy alone is insufficient. The evaluation suite employs task-tailored quantitative metrics:

### 1.1 Binary Screening Metrics (Parkinsonian Pattern vs Control)
- **Primary Metric:** **ROC-AUC** (Area Under the Receiver Operating Characteristic Curve) — measures discriminative ranking ability independent of decision threshold.
- **Sensitivity (Recall at Threshold):** $\text{TP} / (\text{TP} + \text{FN})$ — vital in medical screening to minimize false negatives (missed cases).
- **Specificity:** $\text{TN} / (\text{TN} + \text{FP})$ — ensures healthy individuals are not unduly distressed by high false-positive rates.
- **Sensitivity at 90% Specificity:** Clinically actionable metric determining detection rate under low false-alarm operational constraints.
- **F1 Score & Precision-Recall AUC (PR-AUC):** Harmonized precision-recall balance under imbalanced clinical prevalences.
- **Optimal Threshold Selection:** Determined objectively on the validation partition via Youden’s $J$ statistic:
  $$J = \text{Sensitivity} + \text{Specificity} - 1$$
  The chosen threshold is frozen and evaluated blindly on the test partition.

### 1.2 Ordinal Motor Score Metrics (Severity Estimation: 0 to 4)
- **Quadratic Weighted Kappa (QWK):** Measures agreement between predicted motor scores and clinical rater scores, heavily penalizing large discrepancies (e.g., predicting 0 when real is 3).
- **Mean Absolute Error (MAE):** $\frac{1}{N} \sum |y_i - \hat{y}_i|$ — average error in rating units.
- **Within-1 Accuracy:** Percentage of predictions within $\pm 1$ score of the clinician rating.

---

## 2. Modality Training Plans & Hyperparameters

### 2.1 Modality A: Finger Tapping Model

```text
[ Preprocessed Features (17-D) ] ──> [ 5-Fold Stratified Group CV ] ──> [ Random Forest ]
                                                                               │
                                                                               ▼
                                                                  [ QWK, MAE, Within-1 ]
```

- **Objective:** Predict ordinal tapping impairment score (0, 1, 2, 3+) and binary likelihood $P(\text{score} \ge 1)$.
- **Model Family:** Ensemble of Decision Trees (`RandomForestClassifier`).
- **Baseline Comparison:**
  1. Heuristic Rule-Based Scorer (`features/tapping.py: rule_score`) — deterministic threshold baseline.
  2. Logistic Regression (L2 regularized baseline).
  3. LightGBM / XGBoost Gradient Boosted Decision Trees.
- **Hyperparameter Strategy:**
  - `n_estimators`: 500
  - `criterion`: Gini
  - `class_weight`: `"balanced"`
  - `min_samples_leaf`: 2 (TBD through grid search: $\{1, 2, 4, 8\}$)
  - `max_features`: `"sqrt"` (TBD through grid search: $\{0.3, 0.5, \text{"sqrt"}\}$)
  - `random_state`: 0
- **Stopping & Checkpointing:** Instantaneous training; model serializes to `models/tapping/rf.joblib`.

---

### 2.2 Modality B: Shape Drawing Model

```text
[ 224x224 RGB Spiral Image ] ──> [ EfficientNet-B0 Backbone ] ──> [ Linear(1280, 1) ]
                                          │
                        Phase 1: Warm-up Head (Epochs 1-5)
                        Phase 2: Fine-tune Backbone (Epochs 6-25)
                                          │
                                          ▼
                               [ Val ROC-AUC & Youden Thr ]
```

- **Objective:** Classify spiral image as displaying Parkinsonian dysgraphia / tremor patterns ($y \in \{0, 1\}$).
- **Model Family:** Convolutional Neural Network (EfficientNet-B0).
- **Baseline Comparison:**
  1. Naive ResNet-18 trained from scratch.
  2. ResNet-50 pre-trained on ImageNet.
  3. Support Vector Machine (SVM with RBF kernel) over HOG / Haralick texture features.
- **Hyperparameter Protocol:**
  - `batch_size`: 16
  - `epochs`: 25 (with early stopping patience = 8 on validation ROC-AUC)
  - `warmup_epochs`: 5 (features frozen, head lr = $10^{-3}$)
  - `finetune_lr`: $10^{-4}$ (all layers unfrozen, cosine learning rate decay)
  - `weight_decay`: $10^{-2}$
  - `optimizer`: AdamW ($\beta_1 = 0.9, \beta_2 = 0.999$)
  - `loss_function`: `torch.nn.BCEWithLogitsLoss` with positive class weight $w_{\text{pos}} = (1 - \text{pos}) / \text{pos}$
  - `seed`: 42

---

### 2.3 Modality C: Facial Expression Model (Planned)

```text
[ Facial Dynamics (EAR, MAR, Rigidity) ] ──> [ 5-Fold Group CV ] ──> [ Classifier ]
                                                                           │
                                                                           ▼
                                                                [ Hypomimia ROC-AUC ]
```

- **Objective:** Classify facial interaction sequences as indicating hypomimia / masked facies ($y \in \{0, 1\}$).
- **Candidate Architectures:**
  1. *Candidate 1 (Primary):* Gradient Boosted Decision Tree (LightGBM) over 12 engineered facial kinematic metrics (blink rate, blink duration, smile velocity, facial mobility standard deviation, hemifacial asymmetry).
  2. *Candidate 2:* 1D Temporal Convolutional Network (3-layer 1D-CNN) over raw EAR/MAR time-series.
- **Hyperparameters:** `TBD through experimentation` once clinical facial benchmark data is ingested.

---

## 3. Comprehensive Multimodal Ablation Study Matrix

To rigorously establish the diagnostic utility of each modality, a systematic 7-way ablation experiment will be executed across identical held-out test participant cohorts:

| Experiment ID | Configuration | Finger Tapping | Shape Drawing | Facial Expression | Expected Evaluation Metrics |
| :---: | :--- | :---: | :---: | :---: | :--- |
| **EXP-01** | Unimodal Tapping Baseline | `[✓]` Active | `[ ]` Excluded | `[ ]` Excluded | ROC-AUC, Sens@90%Spec, F1 |
| **EXP-02** | Unimodal Drawing Baseline | `[ ]` Excluded | `[✓]` Active | `[ ]` Excluded | ROC-AUC, Sens@90%Spec, F1 |
| **EXP-03** | Unimodal Facial Baseline  | `[ ]` Excluded | `[ ]` Excluded | `[✓]` Active | ROC-AUC, Sens@90%Spec, F1 |
| **EXP-04** | Bimodal (Tapping + Drawing) | `[✓]` Active | `[✓]` Active | `[ ]` Excluded | ROC-AUC, Sens@90%Spec, $\Delta\text{AUC}$ vs EXP-01/02 |
| **EXP-05** | Bimodal (Tapping + Facial)  | `[✓]` Active | `[ ]` Excluded | `[✓]` Active | ROC-AUC, Sens@90%Spec, $\Delta\text{AUC}$ vs EXP-01/03 |
| **EXP-06** | Bimodal (Drawing + Facial)  | `[ ]` Excluded | `[✓]` Active | `[✓]` Active | ROC-AUC, Sens@90%Spec, $\Delta\text{AUC}$ vs EXP-02/03 |
| **EXP-07** | Tri-Modal Multimodal Fusion | `[✓]` Active | `[✓]` Active | `[✓]` Active | Full Metrics, Statistical Significance ($p$-value) |

### 3.1 Ablation Hypotheses
- **Hypothesis 1 ($H_1$):** Bimodal Tapping + Drawing (EXP-04) will outperform Unimodal Tapping (EXP-01) by capturing complementary motor deficits (rhythmic fine-motor timing vs continuous visuoperceptual trajectory tremor).
- **Hypothesis 2 ($H_2$):** Tri-Modal Fusion (EXP-07) will yield the highest overall sensitivity at 90% specificity by detecting atypical presentation profiles where motor limbs are mildly affected but facial hypomimia is pronounced.

---

## 4. Model Selection & Promotion Criteria

A trained model candidate will only be promoted to production deployment (`models/<modality>/`) if it satisfies all of the following non-negotiable criteria:

1. **Zero Patient Overlap Verification:** Automated assertion confirmed zero common `subject_id` values between train and test partitions.
2. **Superiority Over Deterministic Baseline:**
   - Tapping ML must exceed Rule-Based Scorer QWK by at least $+0.08$.
   - Drawing CNN must exceed random chance ($\text{ROC-AUC} \ge 0.80$) and beating simple thresholding baselines.
3. **Calibration Quality:** Expected Calibration Error (ECE) $< 0.12$.
4. **Latency Budget Adherence:** Total forward inference time $< 500\text{ ms}$ on standard CPU.
