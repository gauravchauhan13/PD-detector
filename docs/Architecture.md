> **Historical prototype document.** For current NeuroTrace commands, model evidence and limitations, see the [project overview](../README.md). Earlier risk tiers and cross-task weighting are retired.

# System Architecture Specification
## AI-Based Parkinson's Disease Motor Screening System (`parkinsons_ai`)

**Document Version:** 1.0.0  
**Status:** Living Engineering Architecture  
**Target Environments:** Web Browser (WASM) + Local/Cloud Python ASGI Backend

---

## 1. System Overview & Architectural Topology

`parkinsons_ai` utilizes a **hybrid edge-backend architecture**. Compute-intensive, low-latency sensory processing (video ingestion and hand/face tracking) executes directly on the client edge using WebAssembly-accelerated computer vision models. Signal conditioning, high-order kinematic feature extraction, convolutional neural network inference, Grad-CAM attention mapping, and multimodal aggregation execute on an asynchronous Python backend.

### 1.1 High-Level Deployment Topology

```text
+-----------------------------------------------------------------------------------------+
|                                    CLIENT BROWSER                                       |
|                                                                                         |
|  [ WebRTC getUserMedia ]                                                                |
|            |                                                                            |
|            v                                                                            |
|    [ Video Stream ] ----> [ MediaPipe Vision Tasks (WASM) ]                             |
|                                     |                                                   |
|                                     v                                                   |
|                       [ 21 3D Hand Landmarks ]                                          |
|                                     |                                                   |
|            +------------------------+-----------------------+                           |
|            |                                                |                           |
|            v                                                v                           |
|   [ Metric Distance (cm) ]                     [ Landmark Matrix Rows ]                 |
|   [ 3D World / Palm Scale ]                    [ Timestamped Coordinates ]              |
|            |                                                |                           |
|            v                                                |                           |
|  [ Caliper Canvas Overlay ]                                 | (HTTP POST JSON)          |
+-------------------------------------------------------------|---------------------------+
                                                              |
                                                              v
+-----------------------------------------------------------------------------------------+
|                               FASTAPI APPLICATION SERVER                                |
|                                                                                         |
|  [ API Layer: dashboard/api.py ]                                                        |
|    |                                                                                    |
|    +---> /api/tapping  ---> [ Resampling & Savitzky-Golay Filter ]                      |
|    |                             |                                                      |
|    |                             v                                                      |
|    |                        [ 17 Kinematic Features ]                                   |
|    |                             |                                                      |
|    |                             +---> [ Rule-Based Motor Score ]                       |
|    |                             |                                                      |
|    |                             +---> [ Random Forest Classifier ]                     |
|    |                                                                                    |
|    +---> /api/drawing  ---> [ BGR Image Decode ]                                        |
|    |                             |                                                      |
|    |                             v                                                      |
|    |                        [ Illumination Division & Contour Bbox Crop ]               |
|    |                             |                                                      |
|    |                             v                                                      |
|    |                        [ EfficientNet-B0 Forward Pass & Grad-CAM ]                 |
|    |                                                                                    |
|    +---> /api/final    ---> [ Late Decision Fusion Engine ]                             |
|                                  |                                                      |
|                                  v                                                      |
|                             [ Integrated Motor Pattern Risk Report ]                    |
+-----------------------------------------------------------------------------------------+
```

---

## 2. Component Decomposition

The codebase is organized into cleanly decoupled functional domains:

```text
parkinsons_ai/
├── dashboard/               # Web presentation and REST routing layer
│   ├── api.py              # FastAPI endpoints, session caching, model execution routes
│   └── static/
│       └── index.html      # Responsive single-page application with Canvas caliper
├── preprocessing/          # Dataset ingestion & offline transformation pipelines
│   ├── extract_landmarks.py # Video -> MediaPipe frame coordinate extraction
│   └── import_dataset.py   # Multi-dataset directory walking & manifest builder
├── features/               # Domain-specific signal processing & feature extraction
│   └── tapping.py          # Resampling, Savitzky-Golay, peak detector, 17 features
├── models/                 # Model artifacts and validation metadata (git-ignored weights)
│   ├── drawing/            # effnet_b0.pt and meta.json
│   ├── tapping/            # rf.joblib and meta.json
│   └── fusion/             # Multi-modal fusion artifacts
├── training/               # Offline training routines with participant-level splitting
│   ├── train_drawing.py    # EfficientNet-B0 fine-tuning with StratifiedGroupKFold
│   └── train_tapping.py    # Random Forest 5-fold CV with QWK / MAE evaluation
├── inference/              # Stateless model wrappers and explainability logic
│   ├── drawing.py          # Preprocessing, forward pass, Grad-CAM generation
│   ├── tapping.py          # Feature ingestion, score prediction, likelihood extraction
│   └── fusion.py           # Late probability aggregation with configurable thresholds
├── evaluation/             # Statistical evaluation and diagnostic metrics
│   └── metrics.py          # Binary classification reports, Youden's J thresholding
├── utils/                  # Common paths, global constants, and regulatory disclaimers
│   └── common.py           # Path resolution, model file constants, research disclaimer
└── tests/                  # Automated integration and unit tests
    └── test_tapping.py     # Signal detection, noise rejection, and API verification
```

---

## 3. Data Flow Architecture

### 3.1 Finger Tapping Pipeline Flow

```text
[ Patient Hand in Camera ]
           │
           ▼
[ Browser getUserMedia (640x480 @ 60fps) ]
           │
           ▼
[ MediaPipe HandLandmarker (WASM) ]
  ├── 2D Image Coordinates: l[k] (Normalized [0, 1])
  └── 3D World Coordinates: wl[k] (Meters from wrist)
           │
           ├───> [ Client Real-Time Caliper Calculation ]
           │       ├── Metric Gap: ||wl[4] - wl[8]|| * 100 - 1.25 cm
           │       ├── Palm Scale Fallback: (||l[4]-l[8]|| / ||l[0]-l[9]||) * 9.5 cm
           │       └── Rendered on HTML5 Canvas Overlay at 60 FPS
           │
           ▼ (On "Start Test" Completion)
[ Client Packages Frame Matrix ]
  Row: [t_ms, x4, y4, x8, y8, x0, y0, x9, y9]
           │
           ▼ (HTTP POST /api/tapping)
[ Backend Signal Conditioning: features/tapping.py ]
  ├── 1. Uniform Time Grid Interpolation: 50 Hz (dt = 0.02s)
  ├── 2. Spatial Normalization: thumb_index_dist / hand_size (wrist to middle MCP)
  └── 3. Savitzky-Golay Smoothing: window=max(int(0.12*50)|1, 5), poly=2
           │
           ▼
[ Peak & Valley Detection: scipy.signal.find_peaks ]
  ├── Prominence Threshold: max(0.12 * range, 0.05)
  ├── Minimum Peak Separation: 0.12 * 50 = 6 frames
  └── Base Interpolation: mean of left & right valley inflections
           │
           ▼
[ Kinematic Feature Engine ]
  └── Generates 17-dimensional vector (f_ml = first 10 taps; f_all = full session)
           │
           ├───> [ Heuristic Rule-Based Scorer ]
           │       └── Computes motor score 0 to 4 based on rate, arrests, decay
           │
           └───> [ Random Forest Estimator: models/tapping/rf.joblib ]
                   └── ML Score (0-3+) and Motor Pattern Likelihood P(score >= 1)
```

### 3.2 Shape Drawing Pipeline Flow

```text
[ Digitized Spiral Image (.png/.jpg) ]
           │
           ▼ (HTTP POST multipart/form-data /api/drawing)
[ Backend Image Preprocessor: inference/drawing.py ]
  ├── 1. Grayscale Conversion: cv2.cvtColor(BGR2GRAY)
  ├── 2. Denoising: GaussianBlur(5x5)
  ├── 3. Illumination Correction: divide(g, medianBlur(g, 51), scale=255)
  ├── 4. Active Stroke Cropping: Bounding box around pixels < 128 (10px margin)
  ├── 5. Centered Square Padding: Constant background (255)
  └── 6. Resampling: cv2.resize((224, 224), INTER_AREA)
           │
           ▼
[ Model Input Tensor Generation ]
  ├── 3-Channel Replication: [G, G, G]
  ├── Pixel Normalization: / 255.0
  └── ImageNet Standardization: (x - [0.485, 0.456, 0.406]) / [0.229, 0.224, 0.225]
           │
           ▼
[ Deep Neural Network Inference: EfficientNet-B0 ]
  ├── Pretrained ImageNet feature extractor: m.features
  ├── Custom Binary Classifier Head: Linear(in_features=1280, out_features=1)
  └── Sigmoid Activation: p = sigmoid(z) -> P(Parkinsonian Pattern)
           │
           ▼
[ Visual Explainability: pytorch_grad_cam.GradCAM ]
  ├── Target Layer: m.features[-1] (Conv2dNormActivation)
  ├── Activation Gradients: d(output) / d(features[-1])
  ├── Heatmap Rendering: Jet Colormap overlay on original drawing
  └── Output: Base64-encoded PNG strings for UI display
```

---

## 4. Proposed Multimodal ML Subsystem Architecture

To support the planned tri-modal clinical research screening system, the architecture will expand to ingest and fuse three complementary motor modalities:

```text
========================================================================================
                                MULTIMODAL INGESTION LAYER
========================================================================================
   [ Modality A: Tapping ]         [ Modality B: Drawing ]        [ Modality C: Facial ]
   Kinematic Landmark Stream       Digitized Pen/Spiral Img       Webcam Facial Stream
              │                               │                              │
              ▼                               ▼                              ▼
  [ 50Hz Signal Processing ]       [ Illumination / Crop ]        [ Face Alignment & EAR ]
              │                               │                              │
              ▼                               ▼                              ▼
  [ 17-D Kinematic Vector ]        [ 224x224 RGB Tensor ]         [ Dynamic Temporal Seq ]
========================================================================================
                                FEATURE ENCODING LAYER
========================================================================================
              │                               │                              │
              ▼                               ▼                              ▼
     [ Random Forest or ]             [ EfficientNet-B0 ]            [ MobileNetV3 / ]
     [ 1D-CNN Encoder ]               [ Spatial Encoder ]            [ 1D-CNN Landmark Net ]
              │                               │                              │
              ▼                               ▼                              ▼
    Tapping Embedding (d_t)         Drawing Embedding (d_d)        Facial Embedding (d_f)
       or P_tap in [0, 1]              or P_draw in [0, 1]            or P_face in [0, 1]
========================================================================================
                               MULTIMODAL FUSION LAYER
========================================================================================
              │                               │                              │
              └───────────────────────┬───────┴──────────────────────────────┘
                                      │
       +------------------------------+------------------------------+
       │                                                             │
       v (Strategy 1: Late Fusion)                                   v (Strategy 2: Intermediate)
 [ Dynamic Uncertainty-Weighted ]                             [ Concatenated Latent Vector ]
 [ Probability Aggregator ]                                   [ [d_t || d_d || d_f] ]
       │                                                             │
       │                                                             v
       │                                                    [ Multimodal Fusion MLP ]
       │                                                    [ Linear -> ReLU -> Dropout ]
       │                                                             │
       +──────────────────────────────┬──────────────────────────────+
                                      │
                                      v
========================================================================================
                                SCREENING & EXPLAINABILITY
========================================================================================
                     [ Calibrated Multimodal Risk Score ]
                                      │
              +-----------------------+-----------------------+
              │                                               │
              v                                               v
    [ Modality Contributions ]                      [ Clinical Explainability ]
    - Tapping Weight & Decay                        - Grad-CAM Spatial Heatmap
    - Drawing Spatial Irregularity                  - Blink / Hypomimia Ratios
    - Facial Hypomimia Score                        - Feature Importance Rankings
```

---

## 5. Storage & Persistence Architecture

Currently, `parkinsons_ai` utilizes lightweight, decoupled persistence mechanisms:

1. **Client Session Store (In-Memory):**
   - Implemented as an ephemeral Python dictionary `SESS: dict = {}` in `dashboard/api.py`.
   - Keys: `session_id` string (e.g., `S-mvgd12a`).
   - Values: Stored sub-dictionaries holding latest likelihoods and motor scores for `left`, `right`, and `drawing`.
2. **Model Artifact Repository (Filesystem):**
   - Directory: `models/<modality>/`
   - Weight format: PyTorch `.pt` binary weights (`effnet_b0.pt`) and Scikit-Learn `.joblib` serialized pipelines (`rf.joblib`).
   - Schema metadata: JSON sidecar files (`meta.json`) recording evaluation metrics, Youden optimal thresholds, random seeds, and class distributions.
3. **Dataset Ingestion Storage (Filesystem):**
   - Directory: `data/`
   - `data/raw/<dataset>/`: External dataset repositories (e.g., `handpd/`, `kaggle_spiral/`, `pd4t/`).
   - `data/processed/`: Standardized CSV manifests (`drawing_manifest.csv`, `tapping_manifest.csv`).
   - `data/splits/`: Immutable train/validation/test assignment CSVs preserving subject grouping (`drawing_split.csv`).

---

## 6. Dependency & Inter-Module Interface Graph

```text
[ dashboard/api.py ]
    │
    ├──> imports features.tapping.analyze
    │         └── scipy.signal (find_peaks, savgol_filter), numpy
    │
    ├──> imports inference.tapping
    │         ├── joblib, json
    │         └── utils.common (TAP_MODEL, TAP_META)
    │
    ├──> imports inference.drawing
    │         ├── cv2, numpy, torch, torchvision, pytorch_grad_cam
    │         └── utils.common (DRAW_MODEL, DRAW_META)
    │
    ├──> imports inference.fusion.fuse
    │
    └──> imports utils.common.DISCLAIMER

[ training/train_drawing.py ]
    ├──> imports inference.drawing.preprocess, MEAN, STD
    ├──> imports evaluation.metrics.binary_report, youden_threshold
    └──> imports utils.common (DRAW_MODEL, DRAW_META, ROOT)

[ training/train_tapping.py ]
    ├──> imports preprocessing.extract_landmarks.video_to_frames
    │         └── cv2, mediapipe
    ├──> imports features.tapping.analyze, FEATURE_NAMES
    ├──> imports evaluation.metrics.binary_report
    └──> imports utils.common (TAP_MODEL, TAP_META, ROOT)
```

---

## 7. Deployment Boundaries & Resource Budgets

| Metric | Target Budget | Observed Architecture Reality |
| :--- | :--- | :--- |
| **Client Memory Footprint** | $< 250\text{ MB}$ | ~180 MB (Chrome tab with WASM HandLandmarker) |
| **Client Frame Rate** | $\ge 30\text{ FPS}$ | 50–60 FPS on modern laptop hardware |
| **Backend Memory (Idle)** | $< 300\text{ MB}$ | ~120 MB (FastAPI + PyTorch CPU initialized) |
| **Backend Latency (Tapping)** | $< 150\text{ ms}$ | ~45 ms for 60-second coordinate matrix |
| **Backend Latency (Drawing)** | $< 800\text{ ms}$ | ~320 ms on CPU including Grad-CAM render |
| **Network Payload (Per Test)**| $< 100\text{ KB}$ | ~35 KB (Tapping coordinates JSON) |
