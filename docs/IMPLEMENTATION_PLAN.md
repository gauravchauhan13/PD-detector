> **Historical prototype document.** For current NeuroTrace commands, model evidence and limitations, see the [project overview](../README.md). Earlier risk tiers and cross-task weighting are retired.

# Engineering Implementation Plan & Roadmap
## AI-Based Parkinson's Disease Motor Screening System (`parkinsons_ai`)

**Document Version:** 1.0.0  
**Status:** Living Engineering Plan  
**Lifecycle Stage:** Transition from Foundation/Signal Engineering to Multimodal ML Training

---

## 1. Historical Completed Phases (Repository Ground Truth)

The following phases have been verified as implemented in the codebase:

### Phase 1 — Project Foundation, API Infrastructure & Disclaimer Enforcement `[✓ COMPLETE]`
- **Implemented:**
  - FastAPI asynchronous server setup with unified static serving (`dashboard/api.py`).
  - Baseline endpoints: `/api/status`, `/api/tapping`, `/api/drawing`, `/api/final/{sid}`.
  - Ephemeral session management (`SESS` dict).
  - Standardized regulatory research disclaimer integrated into API responses and UI footer.
  - Test harness with synthetic signal generation (`tests/test_tapping.py`).

### Phase 2 — Finger Tapping Kinematic Signal Engine `[✓ COMPLETE]`
- **Implemented:**
  - Browser-side MediaPipe HandLandmarker initialization and coordinate matrix streaming.
  - Signal conditioning pipeline (`features/tapping.py`): 50 Hz resampling, Savitzky-Golay smoothing, peak/valley detection.
  - 17-dimensional kinematic feature vector extraction (taps, intervals, rhythm CV, amplitude decrement, interruptions, arrests).
  - Rule-based motor score (0–4) implementation based on heuristic clinical thresholds.
  - Offline video landmark extractor (`preprocessing/extract_landmarks.py`).

### Phase 3 — Shape Drawing Preprocessing & Grad-CAM Explainability `[✓ COMPLETE]`
- **Implemented:**
  - Static image upload interface with experimental shape gating (spiral supported; square/triangle flagged).
  - Image preprocessing pipeline (`inference/drawing.py`): grayscale conversion, Gaussian blur, illumination division with $51 \times 51$ median blur, contour bounding-box cropping, square centering pad, and resize to $224 \times 224$.
  - EfficientNet-B0 transfer learning architecture definition.
  - Grad-CAM visual attention overlay using `pytorch-grad-cam`.
  - Dataset manifest generator with subject regex parsing (`preprocessing/import_dataset.py`).

### Phase 4 — Real-Time Camera Caliper & Metric Distance in cm `[✓ COMPLETE]`
- **Implemented:**
  - Real-time Euclidean distance calculation between Thumb Tip (Landmark 4) and Index Tip (Landmark 8).
  - Dual-method calculation: 3D `worldLandmarks` (in meters) with fallback to palm-normalized anatomical ratio (9.5 cm reference).
  - Surface contact calibration ($1.85\text{ cm}$ fingertip pad thickness offset) and one-click `Calibrate Zero (Touch)`.
  - High-contrast visual caliper overlay on canvas with mirror-corrected text rendering.
  - Prominent real-time "Thumb–Index Distance" card in the dashboard.

### Phase 5 — Drawing Model Training on HandPD `[✓ COMPLETE]`
- **Implemented:**
  - Ingested HandPD Spiral and Wave dataset with regex participant parsing.
  - Fine-tuned `torchvision.models.efficientnet_b0` with AdamW and cosine annealing schedule.
  - 5-fold `StratifiedGroupKFold` split grouped on patient IDs (zero participant leakage).
  - Validated ROC-AUC of 0.9306, test specificity of 100%, and serialized weights to `models/drawing/efficientnet_b0_drawing.pt` & `models/drawing/effnet_b0.pt`.
  - Generated validation metadata sidecar `models/drawing/meta.json`.

### Phase 6 — Finger Tapping Model Training on HUBU-FIS_FT `[✓ COMPLETE]`
- **Implemented:**
  - Ingested HUBU-FIS_FT dataset (234 standardized videos, 118 human participants, neurologist MDS-UPDRS Item 3.4 ground truth).
  - Parallel landmark extraction using 8 MediaPipe worker processes (`preprocessing/extract_hubu_features.py`) with 100% video completion.
  - Trained Balanced Random Forest (500 estimators) with 5-fold `StratifiedGroupKFold` strictly grouped on participant IDs.
  - Achieved 91.45% Within-1 Accuracy, 0.6344 Quadratic Weighted Kappa (vs 0.0517 heuristic rule baseline), and 0.8665 screening ROC-AUC.
  - Serialized model to `models/tapping/rf.joblib` and metadata to `models/tapping/meta.json`.

### Phase 7 — Interactive Drawing Canvas & Shape Optimization `[✓ COMPLETE]`
- **Implemented:**
  - Dual input mode switcher: `[ Draw on Screen ]` (default) and `[ Upload Image ]`.
  - Vector SVG reference shape panel displaying Archimedean Spiral and Meander Wave.
  - Permanent removal of non-clinical shapes (triangle and square) across UI, backend, and tests.
  - Pointer Events API integration with smoothing, pressure support, Undo/Clear, and stroke trajectory logging.
  - Full PNG Blob export bridge to `/api/drawing`.

### Phase 8 — Project-Wide Code Audit, Cleanup & Deduplication `[✓ COMPLETE]`
- **Implemented:**
  - Repository-wide audit eliminating dead code, unused imports, empty files, and empty directories.
  - Clean removal of `explainability/` and `reports/` empty directories.
  - Verified 14/14 unit and integration tests passing.
  - Generated comprehensive `PROJECT_AUDIT_REPORT.md`.

---

## 2. Future Implementation Roadmap (Multimodal Expansion)

```text
Phase 9: Documentation Synchronization & Release Readiness [✓ COMPLETE]
   │
   ├───> Phase 10: Facial Expression Protocol & Preprocessing (WebAssembly FaceLandmarker)
   │        │
   │        v
   │     Phase 11: Facial Hypomimia Model Training & Validation
   │        │
   │        v
   │     Phase 12: Learned Tri-Modal Embedding Fusion (MLP / Attention)
   │        │
   │        v
   │     Phase 13: Clinical PDF / JSON Screening Report Generation
   │        │
   │        v
   │     Phase 14: Comprehensive Tri-Modal Ablation Study
```

---

### Phase 10 — Facial Expression Pipeline & Landmarking Engine
- **Objective:** Develop client-side face landmarking and server-side hypomimia feature extraction.
- **Prerequisites:** MediaPipe `FaceLandmarker` integration into client browser.
- **Implementation Tasks:**
  1. Add WebAssembly MediaPipe `FaceLandmarker` (478 landmarks) to `dashboard/static/index.html`.
  2. Implement client-side face framing guide with yaw/pitch posture validation.
  3. Implement feature extractor (`features/facial.py`):
     - Eye Aspect Ratio (EAR) time-series and blink rate calculation.
     - Mouth Aspect Ratio (MAR) and smile mobility velocity.
     - Global 3D facial coordinate variance across 3-second neutral resting task.
     - Hemifacial symmetry index.
  4. Create REST endpoint `POST /api/facial`.
- **Expected Files:**
  - `features/facial.py`
  - `inference/facial.py`
  - Updated `dashboard/static/index.html` (Card 3: Facial Expression)
- **Testing:** Unit tests verifying EAR/MAR calculations and facial feature extraction from synthetic landmark sequences.
- **Completion Criteria:** Client tracks facial landmarks in real time ($\ge 30\text{ FPS}$) and transmits structured feature rows to `/api/facial`.
- **Documentation to Update:** `Architecture.md`, `SRS.md`, `design.md`, `PROGRESS.md`.

---

### Phase 9 — Facial Expression Model Training
- **Objective:** Train a lightweight spatial-temporal classifier to detect hypomimia patterns.
- **Prerequisites:** Phase 8 complete; facial dataset indexed with participant IDs.
- **Implementation Tasks:**
  1. Build dataset loader and preprocessing transformations for facial landmark trajectories.
  2. Train a lightweight classifier (e.g., Random Forest or 1D-CNN temporal encoder).
  3. Perform 5-fold subject-grouped cross-validation.
  4. Save serialized weights to `models/facial/facial_model.joblib` (or `.pt`) and `models/facial/meta.json`.
- **Expected Files:**
  - `training/train_facial.py`
  - `models/facial/facial_model.joblib`
  - `models/facial/meta.json`
- **Testing:** Synthetic facial trajectory inference test in `tests/test_facial.py`.
- **Completion Criteria:** Validation ROC-AUC $\ge 0.78$ on held-out subject folds.
- **Documentation to Update:** `PROGRESS.md`, `MODEL_CARD.md`, `MODEL_TRAINING_PLAN.md`.

---

### Phase 10 — Individual Modality Calibration & Output Normalization
- **Objective:** Ensure raw model outputs from all three modalities produce well-calibrated screening probabilities.
- **Prerequisites:** Phases 6, 7, and 9 complete.
- **Implementation Tasks:**
  1. Apply Platt Scaling or Isotonic Regression to map raw classifier scores to true empirical probabilities.
  2. Standardize all modality outputs to:
     `{"probability": float, "calibrated_score": int (0-4), "confidence": float}`.
- **Completion Criteria:** Brier score $< 0.15$ on validation sets across all three models.
- **Documentation to Update:** `ML_ARCHITECTURE.md`, `PROGRESS.md`.

---

### Phase 11 — Multimodal Dataset Alignment
- **Objective:** Collate or construct a paired validation set linking tapping, drawing, and facial data per participant.
- **Prerequisites:** Phase 10 complete.
- **Implementation Tasks:**
  1. Generate paired subject evaluation manifest `data/processed/multimodal_paired_manifest.csv`.
  2. Where paired patient datasets do not exist in public domain, construct controlled synthetic pairing splits with statistical correlation modeling to evaluate fusion mechanics.
- **Documentation to Update:** `DATASET_SPECIFICATION.md`, `PROGRESS.md`.

---

### Phase 12 — Multimodal Fusion Engine (Learned & Late Fusion)
- **Objective:** Implement and benchmark tri-modal fusion algorithms.
- **Prerequisites:** Phase 11 complete.
- **Implementation Tasks:**
  1. Upgrade `inference/fusion.py` to support three modalities: Tapping, Drawing, Facial.
  2. Implement Strategy A: Calibrated uncertainty-weighted late fusion.
  3. Implement Strategy B: Learned intermediate embedding fusion MLP.
  4. Implement robust missing-modality degradation handling.
- **Expected Files:**
  - `inference/fusion.py` (updated)
  - `models/fusion/fusion_mlp.pt`
- **Completion Criteria:** Fused model demonstrates statistically significant ROC-AUC gain over any single constituent modality ($p < 0.05$).
- **Documentation to Update:** `Architecture.md`, `decision.md`, `PROGRESS.md`.

---

### Phase 13 — Comprehensive Tri-Modal Ablation Study
- **Objective:** Systematically quantify the marginal contribution of each modality across all 7 combinations.
- **Prerequisites:** Phase 12 complete.
- **Implementation Tasks:**
  1. Execute automated benchmark script running 5-fold CV across:
     - Tapping Only
     - Drawing Only
     - Facial Expression Only
     - Tapping + Drawing
     - Tapping + Facial
     - Drawing + Facial
     - Tapping + Drawing + Facial (Full Multimodal)
  2. Record Accuracy, F1, ROC-AUC, Sensitivity, Specificity, and Sensitivity at 90% Specificity.
  3. Output formatted comparative report to `reports/ablation_study.json` and Markdown summary.
- **Expected Files:**
  - `evaluation/ablation.py`
  - `reports/ablation_study.json`
- **Documentation to Update:** `PROGRESS.md`, `MODEL_TRAINING_PLAN.md`.

---

### Phase 14 — Model Optimization & Production Integration
- **Objective:** Optimize model footprints, verify latency budgets, and update client dashboard.
- **Prerequisites:** Phase 13 complete.
- **Implementation Tasks:**
  1. Quantize PyTorch models (INT8 post-training quantization or TorchScript / ONNX export).
  2. Update client dashboard to display unified tri-modal results, individual radar breakdown, and combined risk score.
  3. Add session PDF/JSON export functionality.
- **Documentation to Update:** `tech.md`, `design.md`, `PROGRESS.md`.

---

### Phase 15 — End-to-End Validation & Release
- **Objective:** Full system verification, security/privacy audit, and final documentation sign-off.
- **Prerequisites:** Phase 14 complete.
- **Implementation Tasks:**
  1. Execute end-to-end regression test suite.
  2. Confirm zero PHI leakage and complete edge-processing compliance.
  3. Conduct cross-browser testing across Chrome, Firefox, Safari, and Edge.
  4. Finalize all Model Cards with empirically measured metrics.
- **Completion Criteria:** All acceptance criteria satisfied; 100% test pass rate; zero outstanding blockers.
- **Documentation to Update:** `PROGRESS.md`, `README.md`.
