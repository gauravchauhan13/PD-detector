> **Historical prototype document.** For current NeuroTrace commands, model evidence and limitations, see the [project overview](../README.md). Earlier risk tiers and cross-task weighting are retired.

# System & Modality Flowcharts
## AI-Based Parkinson's Disease Motor Screening System (`parkinsons_ai`)

**Document Version:** 1.0.0  
**Status:** Living Engineering Flow Specifications  
**Legend:** `[CURRENT FLOW]` = Verified in repository; `[PLANNED FLOW]` = Next implementation stage

---

## 1. Overall End-to-End Application Flow

### 1.1 `[CURRENT FLOW]` End-to-End System Operation

```text
[ USER / OPERATOR ]
        │
        ▼
[ Open Browser: http://127.0.0.1:8000 ]
        │
        ▼
[ Web Client Loads index.html ]
        ├── Generates session ID (e.g. S-mvgd12a)
        ├── Fetches /api/status -> Verifies disclaimer & model training state
        └── Initializes MediaPipe HandLandmarker in WebAssembly
        │
        ▼
[ OPERATOR SELECTS TEST ]
        ├── 1. FINGER TAPPING ──────────────┐
        ├── 2. SHAPE DRAWING ─────────┐     │
        └── 3. COMBINED ASSESSMENT ──┐│     │
                                     ││     │
        ┌────────────────────────────┘│     │
        │                             │     │
        ▼                             ▼     ▼
[ COMBINED ASSESSMENT ]      [ SHAPE DRAWING ]     [ FINGER TAPPING ]
  Calls /api/final/{sid}       Select file           Camera Preview / Start Test
        │                      Uploads image         MediaPipe tracks 21 landmarks
        ▼                              │             Renders live caliper in cm
  Late decision fusion                 ▼             Records frame coordinate matrix
  Combines Tapping & Drawing   FastAPI /api/drawing          │
  Returns Pattern Risk Level   Preprocessing & Grad-CAM      ▼
        │                      Returns prob & attention      FastAPI /api/tapping
        ▼                              │             Resampling & Savitzky-Golay
  Dashboard UI Displays                ▼             17 Features & Rule Score (0-4)
  Final Screening Result       Dashboard UI Renders          │
  (Low / Indeterminate /       Drawing Risk & Heatmap        ▼
   Elevated Risk Pattern)                            Dashboard UI Renders
                                                     Tapping Score & Canvases
```

---

## 2. Finger Tapping Detailed Flows

### 2.1 `[CURRENT FLOW]` Client Camera Preview & Real-Time Caliper Flow

```text
[ Operator Clicks "Camera preview" ]
              │
              ▼
[ navigator.mediaDevices.getUserMedia({width:640, height:480}) ]
              │
              ▼
[ Video Element Plays with CSS scaleX(-1) ]
              │
              ▼
[ Animation Frame Loop (requestAnimationFrame) ]
              │
              ├── Step 1: Verify video.readyState >= 2 && videoWidth > 0
              ├── Step 2: MediaPipe HandLandmarker.detectForVideo(video, timestamp)
              │           Returns: landmarks (2D normalized), worldLandmarks (3D meters)
              │
              ├── Step 3: Compute Real-Time Thumb–Index Distance (getDistInfo)
              │     ├── Method A (3D): (||wl[4]-wl[8]|| / ||wl[0]-wl[9]||) * palm_cm (Scale-Invariant)
              │     ├── Method B (2.5D): (pixel_dist_3d / palm_px) * palm_cm
              │     ├── Adaptive Filter: One-Euro velocity adaptive (alpha 0.35 to 0.95, zero tap lag)
              │     ├── Zero Calibration: max(0.6, min(3.5, raw)) via "Calibrate Zero (Touch)" button
              │     └── Contact Gap: max(0, raw_cm - zero_offset) with soft <=0.20cm touch band
              │
              ├── Step 4: Canvas Mirror-Compensated Caliper Rendering
              │     ├── Clear overlay canvas
              │     ├── Draw bone skeleton & landmark circles
              │     ├── Draw caliper span line with perpendicular mechanical end ticks
              │     ├── Save context -> translate to midpoint -> scale(-1, 1)
              │     ├── Render dark pill badge with cm text (green if <= 0.20cm touch)
              │     └── Restore context
              │
              └── Step 5: Update Dashboard UI Cards
                    ├── Update #liveDist bold display (e.g. "4.8 cm")
                    └── Update #seen tracking indicator
```

### 2.2 `[CURRENT FLOW]` Server Kinematic Processing & Scoring Flow

```text
[ Client POST /api/tapping with {session_id, hand, frames, target} ]
              │
              ▼ (dashboard/api.py: tapping())
[ Validate Hand: must be "left" or "right" ]
              │
              ▼ (features/tapping.py: analyze())
[ build_signal(frames) ]
  ├── Array conversion: [N, 9] matrix (t_ms, x4,y4, x8,y8, x0,y0, x9,y9)
  ├── Time vector: t = (t_ms - t_ms[0]) / 1000.0 (seconds)
  ├── Distance: d = hypot(x4 - x8, y4 - y8)
  ├── Palm size: s = max(hypot(x0 - x9, y0 - y9), 1e-6)
  └── Normalized signal: sig = d / s (hand-size units)
              │
              ▼ (features/tapping.py: detect_taps())
[ Resample & Filter Signal ]
  ├── Uniform time base: tt = np.arange(0, t[-1], 1 / 50.0) (50 Hz)
  ├── Linear interpolation: x = np.interp(tt, t, sig)
  ├── Savitzky-Golay: xs = savgol_filter(x, window=7, polyorder=2)
  ├── Peak detection: scipy.signal.find_peaks(xs, prominence=0.12*range, distance=6)
  └── Amplitude calculation: base = mean of neighboring valleys; amp = xs[p] - base
              │
              ▼ (features/tapping.py: extract_features())
[ Compute 17 Kinematic Features ]
  ├── Temporal: duration, rate, iti_mean, iti_min, iti_max, iti_cv
  ├── Amplitude: amp_mean, amp_max, amp_min, amp_cv, decrement_pct, amp_slope
  └── Irregularities: interruptions, longest_pause, arrests, onset_tap
              │
              ├───> [ rule_score(features, target) ]
              │       Evaluates rate, arrests, pauses, decay -> Score (0-4)
              │
              └───> [ inference/tapping.py: predict(f_ml) ]
                      ├── If TAP_MODEL exists -> Random Forest predicts ML score & P(PD)
                      └── If TAP_MODEL missing -> Returns (null, null)
              │
              ▼
[ Store Result in SESS[session_id][hand] & Return JSON ]
```

---

## 3. Shape Drawing Detailed Flows

### 3.1 `[CURRENT FLOW]` Drawing Analysis & Grad-CAM Pipeline

```text
[ Operator Selects Drawing File (.png / .jpg) & Clicks "Analyze" ]
              │
              ▼ (HTTP POST /api/drawing with multipart form-data)
[ Validate Shape Type ]
  ├── If kind != "spiral" -> Return supported: false (experimental notice)
  └── If kind == "spiral" -> Proceed to image preprocessor
              │
              ▼ (inference/drawing.py: preprocess())
[ Image Conditioning ]
  ├── cv2.imdecode bytes to BGR image
  ├── cv2.cvtColor to Grayscale
  ├── GaussianBlur(5x5)
  ├── Illumination correction: divide(g, medianBlur(g, 51), scale=255)
  ├── Active drawing bounding-box crop (pixels < 128) + 10px margin
  ├── Centered square padding with constant white (255)
  └── cv2.resize to (224, 224)
              │
              ▼ (inference/drawing.py: predict())
[ Model Check ]
  ├── If DRAW_MODEL (models/drawing/effnet_b0.pt) missing:
  │     Return {supported: true, trained: false, message: "Model not trained"}
  │
  └── If DRAW_MODEL exists:
        ├── Standardize tensor: (x / 255.0 - MEAN) / STD
        ├── PyTorch forward pass: EfficientNet-B0
        ├── Sigmoid probability: p = torch.sigmoid(output)[0, 0]
        ├── Score mapping: score = min(4, int(p // 0.2))
        ├── Grad-CAM execution:
        │     cam = GradCAM(model, target_layers=[model.features[-1]])
        │     heatmap = cam(x)[0]
        │     overlay = show_cam_on_image(rgb, heatmap)
        └── Return base64-encoded processed image & Grad-CAM overlay
```

---

## 4. `[PLANNED FLOW]` Facial Expression Assessment Flow

```text
[ Operator Selects Card 3: Facial Expression Assessment ]
              │
              ▼
[ Client Ingestion & Guide ]
  ├── Access webcam via getUserMedia
  ├── Display dashed head-alignment oval guide
  ├── MediaPipe FaceLandmarker tracks 478 3D landmarks at 30+ FPS
  └── Verify user is frontal: |yaw| < 10 deg, |pitch| < 10 deg
              │
              ▼
[ 3-Stage Task Protocol ]
  ├── Stage A (3s): Resting neutral face -> records micro-tremor & masked facies
  ├── Stage B (3s): Maximal voluntary smile / brow raise -> records onset velocity
  └── Stage C (10s): Spontaneous blinking -> records blink count & intervals
              │
              ▼
[ Client Feature Vector Generation ]
  ├── Eye Aspect Ratio (EAR) time-series -> blink rate, duration, frequency
  ├── Mouth Aspect Ratio (MAR) time-series -> smile amplitude, latency
  ├── Global 3D landmark standard deviation -> facial mobility index
  └── Left vs Right hemifacial displacement -> asymmetry ratio
              │
              ▼ (HTTP POST /api/facial)
[ Server Inference & Scoring: inference/facial.py ]
  ├── Ingest feature vector (or landmark trajectory)
  ├── Evaluate via trained facial model (models/facial/facial_model.joblib)
  ├── Compute hypomimia motor score (0-4) and likelihood P(hypomimia)
  └── Return calibrated metrics & facial dynamic waveform data
```

---

## 5. `[PLANNED FLOW]` Tri-Modal Multimodal Fusion Flow

```text
[ Complete Screening Session (Tapping + Drawing + Facial) ]
              │
              ├───────> Tapping Likelihood P_tap in [0, 1]
              ├───────> Drawing Likelihood P_draw in [0, 1]
              └───────> Facial Likelihood P_face in [0, 1]
                                 │
                                 ▼
                     [ /api/final/{session_id} ]
                                 │
            +────────────────────┴────────────────────+
            │                                         │
            v (Strategy 1: Full Tri-Modal Session)   v (Strategy 2: Missing Modalities)
[ Intermediate Embedding Fusion ]             [ Uncertainty-Weighted Late Fusion ]
  ├── Latent embeddings [e_t, e_d, e_f]         ├── Re-normalize available weights
  ├── Multimodal MLP Classifier                 │   c = sum(w_i * P_i) / sum(w_i)
  ├── Cross-modality attention                  └── Output explicit data completeness flag
  └── Unified screening probability                   │
            │                                         │
            └────────────────────┬────────────────────┘
                                 │
                                 ▼
                     [ Calibrated Screening Score ]
                                 │
              +------------------+------------------+
              │                                     │
              ▼                                     ▼
[ Risk Pattern Categorization ]           [ Diagnostic Breakdown ]
  ├── < 0.35: Low-Risk Pattern              ├── Per-modality risk contributions
  ├── 0.35 - 0.60: Indeterminate            ├── Clinical explainability summary
  └── >= 0.60: Elevated Risk Pattern        └── Mandatory non-diagnostic disclaimer
```

---

## 6. Training & Validation Pipeline Flows

### 6.1 `[CURRENT FLOW]` Zero-Leakage Dataset Splitting & Training

```text
[ Raw Clinical Dataset (e.g. HandPD images or PD4T videos) ]
                    │
                    ▼
[ Manifest Generator (preprocessing/import_dataset.py) ]
  ├── Extract subject_id from filename or folder regex
  ├── Tag clinical label: 0 (Healthy) or 1 (Parkinson's)
  └── Write data/processed/drawing_manifest.csv
                    │
                    ▼
[ Stratified Group K-Fold Splitter (training/train_drawing.py) ]
  ├── StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
  ├── Group vector: df.subject_id (Groups patients together)
  ├── Target vector: df.label
  │
  ├── Automated Set-Intersection Assertions:
  │     assert (train_subjects & val_subjects) == empty, "LEAKAGE"
  │     assert (train_subjects & test_subjects) == empty, "LEAKAGE"
  │     assert (val_subjects & test_subjects) == empty, "LEAKAGE"
  │
  └── Write data/splits/drawing_split.csv
                    │
                    ▼
[ Model Training Execution ]
  ├── DataLoader batch size = 16 (Train with rotation/affine/flip aug)
  ├── Optimizer: AdamW, Loss: BCEWithLogitsLoss with pos_weight
  ├── Warm-up Phase: 5 epochs (freeze backbone, train head)
  ├── Fine-tuning Phase: 20 epochs (unfreeze all layers)
  ├── Early stopping: patience = 8 on validation ROC-AUC
  │
  ├── Threshold Optimization: Youden's J statistic on validation ROC
  ├── Final Evaluation:
  │     ├── Image-level binary report
  │     └── Subject-level aggregated report (mean prob per patient)
  │
  └── Atomic Artifact Serialization:
        ├── models/drawing/effnet_b0.pt
        └── models/drawing/meta.json
```
