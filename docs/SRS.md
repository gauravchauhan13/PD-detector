> **Historical prototype document.** For current NeuroTrace commands, model evidence and limitations, see the [project overview](../README.md). Earlier risk tiers and cross-task weighting are retired.

# Software Requirements Specification (SRS)
## AI-Based Parkinson's Disease Motor Screening System (`parkinsons_ai`)

**Document Version:** 1.0.0  
**Status:** Living Engineering Specification  
**Classification:** Research & Educational Use Only  
**Regulatory Notice:** This system is NOT a medical device and is NOT intended for clinical diagnosis.

---

## 1. Introduction

### 1.1 Purpose
This document specifies the software requirements for the **AI-Based Parkinson's Disease Motor Screening System** (`parkinsons_ai`). The system provides automated, quantitative analysis of motor and behavioral biomarkers associated with Parkinsonian motor patterns, spanning three distinct modalities:
1. **Finger Tapping** (kinematic motor speed, rhythm, amplitude decrement, arrests)
2. **Shape Drawing** (spatial dysgraphia, tremor, micro-scale irregularities in spiral drawings)
3. **Facial Expression** (hypomimia, facial bradykinesia, reduced blink rate, diminished dynamic range)

The objective is to offer an accessible, reproducible, and objective screening tool for academic research and educational demonstration, with a clear boundary separating research scoring from official clinical diagnostic procedures (such as the MDS-UPDRS scale).

### 1.2 Scope
- **Current Implemented Scope:**
  - Browser-based real-time video capture and MediaPipe-based hand landmark tracking.
  - Live metric thumb–index distance measurement (in centimeters) with on-canvas caliper visualization.
  - Server-side kinematic signal processing, resampled time-series analysis, and heuristic rule-based motor scoring (0–4).
  - Static drawing image upload, preprocessing (illumination normalization, crop, padding), and Grad-CAM visual attention mapping.
  - Rule-based late fusion framework combining tapping and drawing screening likelihoods.
  - Training scripts for drawing (EfficientNet-B0) and tapping (Random Forest) with strict participant-level leakage prevention.
- **Planned Multimodal ML Scope:**
  - Ingestion and preprocessing of facial video/image capture for hypomimia detection.
  - Model training on actual clinical/public benchmark datasets (HandPD, PD4T, facial benchmark datasets).
  - Intermediate/learned multimodal fusion combining embeddings from all three modalities.
  - Comprehensive ablation study and deployment integration.

### 1.3 Intended Audience
- Machine learning engineers and computer vision researchers developing diagnostic-assistive models.
- Software engineers maintaining the FastAPI backend and HTML5/Canvas dashboard.
- Clinical research collaborators evaluating motor biomarker algorithms.

---

## 2. General System Description

### 2.1 User Personas & Characteristics
1. **Clinical Research Assistant / Operator:** Initiates screening sessions, sets patient/session IDs, guides subjects through tapping and drawing protocols, views live metrics and explainability outputs.
2. **Study Participant / Subject:** Sits in front of a standard webcam with adequate lighting; taps thumb and index finger; uploads drawn spiral templates; presents neutral and dynamic facial expressions.
3. **ML Researcher:** Ingests external datasets, trains modality-specific backbones, evaluates cross-validation reports, verifies participant-level data separation.

### 2.2 Operating Environment
- **Client (Frontend):** Modern desktop/laptop web browser (Google Chrome >= 100, Mozilla Firefox >= 110, Microsoft Edge >= 100, Apple Safari >= 16) with WebAssembly and WebRTC/`getUserMedia` capabilities.
- **Server (Backend):** Python 3.10–3.12 running FastAPI on Linux, macOS, or Windows (tested on Windows 11, Python 3.12).
- **Compute Constraints:** Lightweight client inference via MediaPipe WASM. Server inference must run within standard CPU constraints (< 500 ms latency per static request; GPU optional for batch training).

---

## 3. Current Implemented Functional Requirements

### 3.1 Session & System Management
- **FR-SYS-01 (Session Tracking):** The system shall assign an auto-generated unique session identifier (prefixed with `S-` followed by base-36 timestamp) upon page initialization. The operator may manually override this ID.
- **FR-SYS-02 (System Status Verification):** The system shall expose `GET /api/status` returning the training status of all backend models (`trained: true/false`), metadata metrics if available, and the non-negotiable research disclaimer.
- **FR-SYS-03 (Disclaimer Presentation):** The system shall permanently display the mandatory medical disclaimer on all client views and report endpoints:
  > *"This system is developed for academic research and educational screening purposes. It is not a medical diagnostic device and should not be used as a substitute for assessment by a qualified healthcare professional."*

### 3.2 Modality 1: Finger Tapping (Current Implementation)
- **FR-TAP-01 (Camera Preview & Mirroring):** The client shall display a horizontally mirrored video preview (`scaleX(-1)`) via WebRTC `navigator.mediaDevices.getUserMedia` at a minimum resolution of 640x480.
- **FR-TAP-02 (Hand Landmark Tracking):** The client shall initialize MediaPipe `HandLandmarker` (v0.10.14) in `VIDEO` mode, tracking 21 3D landmarks for up to 2 hands concurrently.
- **FR-TAP-03 (Live Distance Metric in cm):** The client shall compute the real-time distance between Thumb Tip (Landmark 4) and Index Tip (Landmark 8) in centimeters:
  - *Primary Calculation:* Scale-invariant 3D ratio of Euclidean tip norm divided by 3D palm length (Wrist 0 to Middle MCP 9) from MediaPipe `worldLandmarks`, scaled by the user's anatomical palm length ($L_{\text{palm}}$, default 8.5 cm).
  - *Fallback Calculation:* 2.5D normalized landmark distance with depth $z$, normalized by 2D palm pixel length.
  - *Surface Gap Calibration:* Subtraction of fingertip pad flesh thickness (baseline $1.85\text{ cm}$) with dynamic touch adaptation and a one-click `Calibrate Zero (Touch)` control so touching fingertips register accurately as $0.0\text{ cm (Touch)}$.
  - *Velocity-Adaptive Low-Pass Filter:* One-Euro adaptive filter smoothing ($\alpha \in [0.35, 0.95]$) preventing lag during rapid motor tapping while maintaining rock-solid decimal display when stationary.
- **FR-TAP-04 (Mechanical Caliper Overlay & Meter):** The client shall draw a precision mechanical caliper on the mirrored canvas with perpendicular crossbar ticks, green touch confirmation ring, aperture progress gauge, and centered mirror-compensated centimeter badge.
- **FR-TAP-05 (Recording & Frame Packaging):** When the operator starts the tapping test, the client shall collect timestamped coordinate rows `[timestamp_ms, x4, y4, x8, y8, x0, y0, x9, y9]` across the duration of the test (up to 60 seconds or until target taps are reached).
- **FR-TAP-06 (Signal Conditioning):** The backend (`features/tapping.py`) shall resample the raw landmark time-series to a uniform 50 Hz grid, compute normalized thumb–index distance relative to hand size, and smooth the signal using a Savitzky-Golay filter (window length 5–7 samples, polynomial order 2).
- **FR-TAP-07 (Kinematic Feature Extraction):** The backend shall extract exactly 17 kinematic features:
  `n_taps`, `duration`, `rate`, `iti_mean`, `iti_min`, `iti_max`, `iti_cv`, `amp_mean`, `amp_max`, `amp_min`, `amp_cv`, `decrement_pct`, `amp_slope`, `interruptions`, `longest_pause`, `arrests`, and `onset_tap`.
- **FR-TAP-08 (Rule-Based Motor Scoring):** The backend shall compute an integer motor score (0–4) using heuristic thresholds evaluating tapping rhythm, rate, interruptions, arrests, and amplitude decay.
- **FR-TAP-09 (ML Score Interface):** The backend shall pass the first 10 taps' features to `models/tapping/rf.joblib` if trained, returning the predicted score and motor-pattern likelihood $P(\text{score} \ge 1)$. If the model file is absent, it shall gracefully return `ml_score: null` and `likelihood: null`.

### 3.3 Modality 2: Shape Drawing (Current Implementation)
- **FR-DRW-01 (Dual Input Modes):** The client shall support two mutually exclusive input modes:
  1. `Draw on Screen` (default): An interactive HTML5 canvas allowing direct user drawing via mouse, touchscreen, or stylus with Pointer Events API, `touch-action: none`, devicePixelRatio coordinate correction, and rounded stroke styling.
  2. `Upload Image`: Legacy file upload supporting `.png`, `.jpg`, `.jpeg`, and `.bmp` files.
- **FR-DRW-02 (Segregated Reference Shape Panel):** In `Draw on Screen` mode, the client shall display an example template panel ("Example — Copy this shape") adjacent to the drawing canvas ("Your Drawing"). Reference shapes shall be rendered as crisp SVG vectors (Archimedean spiral and meander wave) dynamically updating according to the selected drawing type, and strictly segregated from the user canvas to prevent model contamination. Triangle and square tests have been permanently removed to focus on validated clinical drawing tasks.
- **FR-DRW-03 (Drawing Canvas Controls & Shortcuts):** The drawing board shall provide:
  - `Undo` button and `Ctrl/Cmd + Z` keyboard shortcut removing the most recent stroke.
  - `Clear` button erasing all canvas strokes and resetting trajectory buffers.
  - `Analyze Drawing` button, dynamically disabled when the canvas is empty or has fewer than 8 trajectory points.
- **FR-DRW-04 (Raw Kinematic Trajectory Capture):** While drawing, the client shall record discrete strokes composed of point tuples `{ x: number, y: number, timestamp: number, pressure: number | null, strokeId: number }` stored in memory for future temporal kinematic analysis (drawing velocity, acceleration, tremor, pause duration, hesitation).
- **FR-DRW-05 (Unified Image Preprocessing & Inference Bridge):** When `Analyze Drawing` is clicked, the canvas shall be converted to a PNG Blob and submitted to `POST /api/drawing`. Both uploaded images and canvas drawings shall be preprocessed through the identical backend pipeline (`inference/drawing.py`):
  1. Decode raw bytes to BGR image.
  2. Convert to grayscale and apply Gaussian blur ($5 \times 5$).
  3. Correct non-uniform illumination by dividing by a heavy median-blurred background ($51 \times 51$) and normalizing to $[0, 255]$.
  4. Segment the active drawing contour (pixels $< 128$) and crop to its bounding box with 10 px margin.
  5. Center and square-pad the crop with a white background ($255$).
  6. Resize via bilinear interpolation to $224 \times 224$ pixels.
- **FR-DRW-06 (Shape Gating):** Archimedean spiral and Meander wave are supported by the trained EfficientNet-B0 model. Legacy or obsolete shapes (triangle, square) are rejected by both client and backend.
- **FR-DRW-07 (CNN Prediction & Grad-CAM Visual Attention):** The backend executes forward inference through `models/drawing/efficientnet_b0_drawing.pt` / `effnet_b0.pt` outputting a calibrated sigmoid probability and AI Drawing Motor Score (0–4), accompanied by a Grad-CAM heatmap generated from `features[-1]`.
- **FR-DRW-08 (Dynamic Modality Disclaimers):** Results shall display dynamic notices distinguishing data sources:
  - For uploaded images: *"Uploaded static images cannot provide drawing speed or pause information."*
  - For canvas drawings: *"Drawing trajectory data captured during this session can support future analysis of timing, pauses, and stroke dynamics. The current model analyzes the completed drawing image. Trajectory data is recorded separately for future temporal analysis."*

### 3.4 Fusion & Reporting (Current Implementation)
- **FR-FUS-01 (Late Fusion Aggregation):** The backend (`inference/fusion.py`) shall aggregate available modality likelihoods:
  - If both tapping hands are evaluated, the worse side (`max(left, right)`) represents the tapping likelihood.
  - Combines tapping and drawing with assigned weights ($W_{\text{tap}} = 0.5, W_{\text{draw}} = 0.5$).
- **FR-FUS-02 (Pattern Risk Categorization):** The combined score $c \in [0, 1]$ shall map to categorical screening bands:
  - $c < 0.35$: "Low-Risk Pattern"
  - $0.35 \le c < 0.60$: "Indeterminate Pattern"
  - $c \ge 0.60$: "Elevated Risk Pattern"
- **FR-FUS-03 (Missing Modality Tolerance):** If only one modality is evaluated, fusion shall re-normalize across available modalities. If no trained models are present, it shall return `combined: null`.

---

## 4. Multimodal ML Implementation Status & Future Roadmap

### 4.1 Modality 1: Finger Tapping ML [✓ IMPLEMENTED]
- **FR-ML-TAP-01 (Automated Dataset Ingestion):** Built automated manifest generation for the clinical HUBU-FIS_FT dataset (`data/processed/hubu_manifest.csv`) indexing 234 standardized videos across 118 human participants with ground truth MDS-UPDRS Item 3.4 ratings (0–3).
- **FR-ML-TAP-02 (Participant-Grouped Cross-Validation):** Enforced 5-fold Stratified Group K-Fold cross-validation grouped strictly on `subject_id` to guarantee zero data leakage between training and validation folds.
- **FR-ML-TAP-03 (Classifier Training & Serialization):** Trained a Balanced Random Forest (500 estimators) on the 17-feature vector, achieving 91.45% within-1 accuracy, QWK of 0.6344, and screening ROC-AUC of 0.8665, serialized to `models/tapping/rf.joblib` with validation metrics in `meta.json`.

### 4.2 Modality 2: Shape Drawing ML [✓ IMPLEMENTED]
- **FR-ML-DRW-01 (Multi-Dataset Manifest Builder):** Implemented unified manifest generation indexing HandPD spiral and wave drawings with explicit dataset tagging and subject identification.
- **FR-ML-DRW-02 (Leakage Prevention Check):** Ensured no participant ID appears in both training and test/validation partitions via `StratifiedGroupKFold`.
- **FR-ML-DRW-03 (Two-Phase Fine-Tuning):** Executed transfer learning on EfficientNet-B0 with AdamW optimizer, cosine decay, and early stopping on validation ROC-AUC (0.9306).
- **FR-ML-DRW-04 (Subject-Level Aggregated Evaluation):** Computed evaluation metrics at image-level and subject-level (ROC-AUC = 0.75, Precision = 100%).

### 4.3 Modality 3: Facial Expression Assessment (New Modality)
- **FR-ML-FAC-01 (Facial Video Capture UI):** Introduce a camera-based facial assessment interface prompting the participant to perform standard facial motor tasks:
  1. Neutral resting face (3 seconds) to detect masked facies / hypomimia.
  2. Sustained maximum smile / brow raise (3 seconds) to measure dynamic mobility and voluntary expression amplitude.
  3. Free spontaneous blinking (5 seconds) to quantify spontaneous blink frequency.
- **FR-ML-FAC-02 (Client-Side Face Landmarking):** Integrate MediaPipe `FaceLandmarker` (478 3D facial landmarks) or equivalent lightweight detector to track facial landmark displacement and blink intervals in real time.
- **FR-ML-FAC-03 (Facial Feature Engineering):** Extract quantitative hypomimia indicators:
  - Eye Aspect Ratio (EAR) for blink rate and blink duration calculation.
  - Mouth Aspect Ratio (MAR) and Lip Corner Velocity during maximum smile.
  - Facial mobility variance (global 3D standard deviation of eyebrow, eyelid, and mouth landmark coordinates across the session).
  - Symmetry index comparing left vs right hemifacial displacement.
- **FR-ML-FAC-04 (Lightweight Facial Model):** Implement a lightweight spatial-temporal classifier (e.g., MobileNetV3 backbone or 1D-CNN over landmark trajectories) outputting a hypomimia screening probability $P(\text{hypomimia})$.

### 4.4 Multimodal Fusion Engine (Next Stage)
- **FR-ML-FUS-01 (Tri-Modal Architecture):** Expand the fusion architecture to ingest:
  1. Finger Tapping kinematic embedding or calibrated probability.
  2. Shape Drawing spatial embedding or calibrated probability.
  3. Facial Expression kinematic/image embedding or calibrated probability.
- **FR-ML-FUS-02 (Fusion Strategies):** Implement and benchmark:
  - *Strategy 1 (Late Decision Fusion):* Uncertainty-weighted Bayesian combination of calibrated probabilities.
  - *Strategy 2 (Intermediate Feature Fusion):* Concatenation of modality-specific feature embeddings into a shallow MLP classifier with dropout regularization.
- **FR-ML-FUS-03 (Graceful Modality Dropout):** The fusion engine must maintain valid inference when 1 or 2 modalities are absent or corrupted, producing a normalized confidence score and explicit uncertainty flag.

---

## 5. Non-Functional Requirements (NFR)

### 5.1 Performance & Latency
- **NFR-PERF-01 (Real-Time Landmarking):** In-browser hand and face landmarking must sustain $\ge 25$ frames per second on standard consumer hardware (integrated GPU / quad-core CPU).
- **NFR-PERF-02 (API Response Time):** Server-side tapping feature extraction and inference must execute in $< 200\text{ ms}$ for a 60-second frame sequence. Static image drawing inference and Grad-CAM generation must execute in $< 600\text{ ms}$ on CPU.
- **NFR-PERF-03 (Asset Size):** Web application bundle and CDN assets must download and initialize in $< 3.0\text{ seconds}$ on standard broadband connections.

### 5.2 Reliability & Fault Tolerance
- **NFR-REL-01 (Graceful Model Absence):** The system must remain fully operational for capture, preprocessing, and rule-based evaluation even when zero pre-trained model weights are present on disk.
- **NFR-REL-02 (Input Validation):** All API endpoints must reject malformed, corrupted, or undersized inputs (e.g., $< 20$ tapping frames, non-image files) with descriptive HTTP 400/422 responses.

### 5.3 Security, Privacy & Ethics
- **NFR-SEC-01 (Local Video Processing):** Camera video streams for finger tapping and facial expression MUST be processed locally in the client browser using WebAssembly. Raw video streams must NEVER be transmitted to or recorded on the backend server without explicit operator configuration.
- **NFR-SEC-02 (No Persistent Personal Identifiers):** Patient/Session IDs must be pseudonymous tokens (`S-<id>`). No Protected Health Information (PHI) such as full names, social security numbers, or dates of birth shall be stored.
- **NFR-SEC-03 (Ephemeral Session State):** In-memory session data must expire or be purgable upon session reset.

### 5.4 Maintainability & Code Quality
- **NFR-MAINT-01 (Single Source of Truth):** Preprocessing and feature extraction logic used during model training must be identical to the logic executed during real-time server inference.
- **NFR-MAINT-02 (Reproducibility):** All training pipelines must lock random seeds (Python, NumPy, PyTorch, Scikit-Learn) and persist split manifests to enable exact reproduction.

---

## 6. Acceptance Criteria
1. **Camera Caliper Verification:** Live camera preview must continuously output distance between index and thumb in centimeters, updating the canvas overlay and stats card with $< 100\text{ ms}$ latency.
2. **Leakage-Free Cross-Validation:** Training scripts must assert zero subject ID overlap between train, val, and test splits with automated assertion checks.
3. **No Fabricated Predictions:** If a model weight file does not exist on disk, the UI and API must explicitly declare "model not trained" and output null probabilities.
4. **End-to-End Test Suite:** All unit and API integration tests in `tests/` must pass with zero failures.
