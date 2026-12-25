> **Historical prototype document.** For current NeuroTrace commands, model evidence and limitations, see the [project overview](../README.md). Earlier risk tiers and cross-task weighting are retired.

# Technology Stack & Environment Specification
## AI-Based Parkinson's Disease Motor Screening System (`parkinsons_ai`)

**Document Version:** 1.0.0  
**Status:** Living Technology Audit  
**Ground Truth Verified:** Python 3.12.6, Windows 11, Chromium Browser

---

## 1. Current Implemented Technology Stack

The following technologies, libraries, and frameworks are actively installed and imported by the repository's source code:

### 1.1 Backend Runtime & Web Server
- **Language / Runtime:** Python 3.10–3.12 (Active environment: Python 3.12.6, 64-bit).
- **Web Framework:** `fastapi >= 0.110.0` (Asynchronous REST API framework).
- **ASGI Server:** `uvicorn[standard] >= 0.28.0` (High-performance event-loop server).
- **Form & File Handling:** `python-multipart` (Multipart parser for drawing uploads).
- **HTTP Client (Testing):** `httpx >= 0.27.0` (Client for FastAPI `TestClient`).

### 1.2 Frontend & Client-Side Computer Vision
- **Markup & Styling:** Vanilla HTML5, CSS3 with responsive CSS Grid/Flexbox and native `@media (prefers-color-scheme: dark)`.
- **Scripting Language:** Vanilla ECMAScript 2022+ (ES Modules, `async/await`, dynamic CDN imports).
- **Edge Vision Engine:** `@mediapipe/tasks-vision@0.10.14` (Google MediaPipe Vision Tasks).
  - Delivered via CDN: `https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14`
  - Model Asset: `hand_landmarker.task` (Float16 quantized, 21 3D landmarks, `VIDEO` running mode).
  - Compute Backend: WebAssembly (`wasm`) + WebGL GPU acceleration.
- **Rendering Context:** HTML5 `<canvas>` 2D Rendering Context with dynamic scaling and mirror inversion (`scaleX(-1)` compensation).

### 1.3 Digital Signal Processing & Scientific Computing
- **Array Math & Numerics:** `numpy >= 1.26.0` (Vector operations, Euclidean distance norms, coordinate matrix manipulation).
- **DataFrames & Manifests:** `pandas >= 2.2.0` (Dataset manifest indexing, participant grouping, aggregation).
- **Signal Processing:** `scipy >= 1.12.0`
  - `scipy.signal.savgol_filter` (Savitzky-Golay polynomial smoothing filter).
  - `scipy.signal.find_peaks` (Topological peak and valley detection with prominence thresholding).

### 1.4 Machine Learning & Computer Vision (Backend)
- **Classical ML & Metrics:** `scikit-learn >= 1.4.0`
  - `sklearn.ensemble.RandomForestClassifier` (Tapping classification).
  - `sklearn.model_selection.StratifiedGroupKFold` (Participant-level cross-validation).
  - `sklearn.metrics` (`cohen_kappa_score`, `accuracy_score`, `mean_absolute_error`, `roc_auc_score`, `roc_curve`, `confusion_matrix`).
- **Model Serialization:** `joblib >= 1.3.0` (Pickling and loading Scikit-Learn pipelines).
- **Deep Learning Framework:** `torch >= 2.2.0`, `torchvision >= 0.17.0`
  - Model architecture: `torchvision.models.efficientnet_b0` (Pre-trained ImageNet weights).
  - Optimizer: `torch.optim.AdamW`.
  - Loss: `torch.nn.BCEWithLogitsLoss`.
- **Explainability:** `pytorch-grad-cam >= 0.2.1` (Gradient-weighted Class Activation Mapping).
- **Image & Video I/O:** `opencv-python >= 4.9.0` (`cv2` for image decode, Gaussian/median filtering, contour cropping, and offline video decoding).

### 1.5 Quality Assurance & Testing
- **Test Framework:** `pytest >= 8.0.0` (Automated test runner).
- **Mocking & Synthesis:** Custom deterministic NumPy synthetic signal generator.

---

## 2. Planned / Candidate Technology Stack (Next Stage)

The following candidates are under active evaluation for the multimodal ML training stage:

### 2.1 Modality C — Facial Expression Analysis
- **Candidate Client Engine:** `@mediapipe/tasks-vision@0.10.14` (`FaceLandmarker` with 478 3D landmarks and blendshapes).
  - *Evaluation Criteria:* Zero-install client execution, real-time 30+ FPS tracking, local privacy compliance.
- **Candidate Facial Model Frameworks:**
  - *Option A (Lightweight 1D-CNN / Random Forest):* Scikit-Learn / PyTorch over engineered facial action features (Blink intervals, EAR, MAR, symmetry). Recommended for high interpretability and low latency.
  - *Option B (MobileNetV3 / EfficientNet-Lite):* PyTorch spatial-temporal video encoder. Requires larger clinical training dataset to prevent overfitting.

### 2.2 Multimodal Fusion Engine
- **Candidate Framework:** PyTorch (`torch.nn.Module`) for learned multi-head embedding fusion with dropout and layer normalization.
- **Candidate Calibrators:** `sklearn.calibration.CalibratedClassifierCV` (Platt scaling / Isotonic regression).

### 2.3 Production Optimization & Deployment
- **Model Quantization:** PyTorch Static Quantization (Post-Training Quantization to INT8) or ONNX Runtime (`onnxruntime >= 1.17.0`).
- **Persistent Storage:** SQLite via `SQLAlchemy >= 2.0.0` or lightweight JSON flat-file storage for session history.
- **Reporting:** `weasyprint` or `reportlab` for standardized PDF clinical screening reports.

---

## 3. Hardware & Execution Profiles

| Execution Target | Hardware Profile | Purpose | Typical Latency |
| :--- | :--- | :--- | :--- |
| **Client Browser** | Standard Core i5 / Apple M1 / Integrated GPU | Video preview, MediaPipe WASM landmarking, canvas caliper | $< 16\text{ ms}$ (60 FPS) |
| **Server Inference** | CPU (2–4 cores, 4 GB RAM) | Tapping signal filtering, 17 features, EfficientNet forward pass, Grad-CAM | $< 400\text{ ms}$ total |
| **Model Training** | NVIDIA GPU (CUDA >= 11.8, 6 GB+ VRAM) or Multi-core CPU | EfficientNet fine-tuning (25 epochs), Random Forest 5-fold CV | ~8–15 min (GPU) |
