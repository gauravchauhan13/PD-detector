> **Historical prototype document.** For current NeuroTrace commands, model evidence and limitations, see the [project overview](../README.md). Earlier risk tiers and cross-task weighting are retired.

# Architecture Decision Records (ADR)
## AI-Based Parkinson's Disease Motor Screening System (`parkinsons_ai`)

**Document Version:** 1.0.0  
**Status:** Living Engineering Records

---

## DEC-001 — Client-Side WebAssembly MediaPipe Landmarking vs Server-Side Video Streaming

- **Date:** 2026-10-18
- **Status:** `Accepted` (Implemented)
- **Context:**
  The finger tapping assessment requires real-time 3D hand tracking at $\ge 30\text{ FPS}$ to measure rapid tapping movements (typically 3–5 taps per second). We had to choose between streaming raw video frames to the server via WebSockets/WebRTC versus running computer vision landmark models locally in the user's browser.
- **Decision:**
  Utilize `@mediapipe/tasks-vision` compiled to WebAssembly running client-side inside the browser. Stream only timestamped coordinate matrices `[t_ms, x4, y4, x8, y8, x0, y0, x9, y9]` to the backend upon test completion.
- **Reason:**
  1. *Zero Video Transmission / Privacy Compliance:* Clinical participant video is processed strictly in client memory. No video streams are transmitted or stored on backend servers.
  2. *Low Latency & High Frame Rate:* Running locally avoids network jitter, packet drops, and bandwidth saturation, enabling consistent 60 FPS landmark extraction.
  3. *Server Scalability:* The backend server does not need expensive GPU hardware or concurrent video decoders; it only processes small numeric coordinate tables ($< 50\text{ KB}$ per session).
- **Alternatives Considered:**
  - *Server-Side OpenCV/MediaPipe with WebSocket Stream:* Rejected due to high bandwidth requirements, latency jitter causing missed tap peaks, and privacy concerns regarding raw video transmission.
  - *WebRTC Media Server (Janus/Kurento):* Rejected due to immense infrastructure complexity and compute costs.
- **Consequences:**
  - *Positive:* Client privacy guaranteed; server compute footprint minimal; instantaneous visual feedback.
  - *Negative:* Client device requires adequate WebAssembly/WebGL performance; older mobile browsers may exhibit lower frame rates.

---

## DEC-002 — Server-Side Signal Processing & Feature Extraction Single Source of Truth

- **Date:** 2026-10-18
- **Status:** `Accepted` (Implemented)
- **Context:**
  While the browser can count taps using simple heuristics for live feedback, machine learning model training and official screening scores require rigorous digital signal processing (uniform resampling, Savitzky-Golay filtering, peak prominence verification, and 17 kinematic features).
- **Decision:**
  Establish `features/tapping.py` on the Python server as the absolute single source of truth for kinematic signal analysis. The client maintains a lightweight heuristic counter solely for real-time visual encouragement during recording, but all persisted scores and ML inputs derive exclusively from server processing.
- **Reason:**
  1. Identical preprocessing logic is executed during offline training (`training/train_tapping.py`) and live inference (`inference/tapping.py`).
  2. Scientific libraries (`scipy.signal.find_peaks`, `scipy.signal.savgol_filter`, `numpy`) provide battle-tested mathematical implementations.
- **Alternatives Considered:**
  - *Client-Side JavaScript Signal Processing:* Rejected because porting Savitzky-Golay and SciPy's complex topological peak prominence algorithms to JS risked subtle numerical discrepancies between training and production inference.
- **Consequences:**
  - *Positive:* Perfect feature consistency between training datasets and live runtime; zero mathematical drift.
  - *Negative:* Full analytical results require a POST network roundtrip upon test completion.

---

## DEC-003 — Mandatory Participant-Grouped Stratification for Data Splitting

- **Date:** 2026-10-19
- **Status:** `Accepted` (Implemented)
- **Context:**
  Medical and behavioral machine learning suffers from widespread data leakage when multiple samples from the same patient (e.g. 5 spiral drawings or multiple tapping trials) are randomly split across train and test sets. A model can memorize a participant's idiosyncratic handwriting or hand size rather than learning generalizable pathology.
- **Decision:**
  Mandate `StratifiedGroupKFold` grouped strictly by `subject_id` for all training scripts. Implement automated code assertions that throw fatal exceptions if any `subject_id` appears in multiple split partitions.
- **Reason:**
  Guarantees that test performance measures true out-of-distribution clinical generalization to unseen individuals rather than participant-specific overfitting.
- **Alternatives Considered:**
  - *Standard Stratified K-Fold / Random Splitting:* Rejected due to severe clinical data leakage and inflated, unreplicable validation scores.
- **Consequences:**
  - *Positive:* Statistically rigorous, publication-grade validation metrics; realistic error rates.
  - *Negative:* Measured validation scores are lower than naive random splits; requires datasets that provide explicit subject IDs.

---

## DEC-004 — Calibrated 3D Metric Caliper with Anthropometric Scaling & Adaptive Filter

- **Date:** 2026-10-20
- **Status:** `Accepted` (Implemented & Refined)
- **Context:**
  The camera preview requires displaying the real-time distance between index finger and thumb in centimeters with clinical-grade accuracy. MediaPipe provides both 2D normalized image landmarks and 3D metric `worldLandmarks` in meters, but MediaPipe's canonical 3D model scale varies from individual anatomy, monocular z-depth has jitter, and hardcoded pad offsets cause "touching fingers displaying non-zero gap" errors.
- **Decision:**
  Implement a calibrated metric caliper pipeline in `dashboard/static/index.html`:
  1. *Scale-Invariant 3D Metric Calculation:* Compute the 3D tip-to-tip distance divided by the 3D palm length (Wrist Landmark 0 to Middle MCP Landmark 9) in MediaPipe `worldLandmarks`, then scale by the user's anatomical palm length ($L_{\text{palm}}$, default 8.5 cm):
     $$D_{\text{tip}} = \frac{\|\mathbf{p}_4 - \mathbf{p}_8\|_2}{\|\mathbf{p}_0 - \mathbf{p}_9\|_2} \times L_{\text{palm}}$$
     This eliminates canonical model scale discrepancies, perspective distortion, and distance-from-camera drift.
  2. *Fallback Scale:* 2.5D normalized landmark distance with depth $z$, normalized by 2D palm pixel length.
  3. *Velocity-Adaptive Low-Pass Filter (One-Euro Principle):*
     $$\alpha = \text{clamp}(0.35 + 0.60 \times (\Delta / 1.5), 0.35, 0.95)$$
     Eliminates lag during rapid finger tapping (up to 5 taps/sec) while maintaining rock-solid, jitter-free decimal readouts when held stationary.
  4. *Personalized Touch Zero Calibration:* Default anthropometric contact offset of $1.85\text{ cm}$ (flesh pad thickness of thumb + index distal phalanges) with dynamic minimum adaptation and an interactive `Calibrate Zero (Touch)` button for user-specific finger thickness calibration.
  5. *Mechanical Caliper Canvas HUD:* Renders perpendicular caliper tick marks, pulsing touch halos, dynamic aperture progress gauge, and mirror-compensated badges.
- **Reason:**
  Combines rigorous 3D spatial geometry with individualized physical calibration, ensuring zero-lag tracking on rapid motor taps and exact `0.0 cm (Touch)` contact detection.
- **Consequences:**
  - *Positive:* Exact zero contact detection, customizable hand scales (Small 7.5cm, Medium 8.5cm, Large 9.5cm, Custom), persistent localStorage calibration, and zero-lag tap amplitude tracking.
  - *Negative:* Highly deformed arthritic hands with severe joint contractures may require manual caliper setting.

---

## DEC-005 — Multimodal Fusion Strategy: Intermediate Latent Fusion vs Late Decision Fusion

- **Date:** 2026-10-20
- **Status:** `Proposed`
- **Context:**
  We must integrate three disparate modalities: continuous 1D kinematic signals (Finger Tapping), 2D spatial pixel images (Shape Drawing), and dynamic facial landmark sequences (Facial Expression). We need to determine the aggregation architecture.
- **Decision:**
  Adopt a **hybrid two-tier fusion approach**:
  1. *Baseline Tier (Late Decision Fusion):* Uncertainty-weighted Bayesian combination of calibrated probabilities $P_m \in [0, 1]$. Serves as the primary operational strategy when some modalities are missing or unperformed.
  2. *Advanced Tier (Intermediate Feature Fusion):* Concatenation of learned modality embeddings into a shallow MLP with dropout regularization, evaluated when all three modalities are completed in a full clinical session.
- **Reason:**
  Early fusion is technically impossible because inputs have completely different modalities and temporal rates. Intermediate fusion allows cross-modal feature learning, while late fusion guarantees graceful degradation when a patient cannot perform drawing or tapping.
- **Alternatives Considered:**
  - *Early Fusion (Raw Feature Concatenation):* Incompatible across image pixels, 50 Hz time-series, and facial landmark coordinates.
  - *Pure Late Fusion Only:* Fails to capture complex cross-modality correlations (e.g., subtle facial hypomimia coupled with minor tapping arrests).
- **Consequences:**
  - *Positive:* Maximum robustness against missing modalities; captures cross-modal interactions when full data is present.
  - *Negative:* Requires maintaining both fusion pipelines and separate calibration steps.

---

## DEC-006 — Convolutional Neural Network Backbone for Shape Drawing Analysis

- **Date:** 2026-10-20
- **Status:** `Proposed` (Partially Implemented in `train_drawing.py`)
- **Context:**
  Screening for Parkinsonian tremor and dysgraphia in spiral drawings requires a computer vision model that can detect micro-irregularities while remaining fast enough to execute on CPU in web environments.
- **Decision:**
  Select **EfficientNet-B0** pre-trained on ImageNet as the spatial feature extractor.
- **Reason:**
  1. Highly parameter-efficient (~5.3M parameters) compared to ResNet-50 (~25.6M parameters).
  2. Compound scaling delivers competitive feature representation with $< 300\text{ ms}$ inference on CPU.
  3. Well-supported by `pytorch-grad-cam` for explainability heatmaps on the final convolutional stage (`features[-1]`).
- **Alternatives Considered:**
  - *ResNet-18 / ResNet-50:* Heavier memory footprint and slower CPU forward passes without measurable accuracy gains on small drawing datasets.
  - *Vision Transformer (ViT):* Prone to severe overfitting on small clinical drawing datasets (< 2,000 images) due to lack of inductive spatial biases.
- **Consequences:**
  - *Positive:* Fast, lightweight CPU inference; high spatial feature quality; seamless Grad-CAM support.
  - *Negative:* Input images must be standardized to $224 \times 224$ pixels, which discards ultra-high-resolution pen stroke details.
