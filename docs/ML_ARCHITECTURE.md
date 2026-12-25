> **Historical prototype document.** For current NeuroTrace commands, model evidence and limitations, see the [project overview](../README.md). Earlier risk tiers and cross-task weighting are retired.

# Machine Learning Subsystem Architecture Specification
## AI-Based Parkinson's Disease Motor Screening System (`parkinsons_ai`)

**Document Version:** 1.0.0  
**Status:** Living ML Subsystem Architecture  
**Scope:** Kinematic Tapping, Spatial Drawing, Dynamic Facial Expression & Multimodal Fusion

---

## 1. Multimodal Machine Learning Overview

The ML subsystem of `parkinsons_ai` processes three distinct behavioral data modalities representing hallmark clinical manifestations of Parkinsonian motor impairment:
1. **Kinematic Hand Motor Control:** Digitized finger tapping time-series reflecting bradykinesia, progressive hypokinesia (amplitude decrement), and motor blocks (arrests).
2. **Fine-Motor Visuoperceptual Control:** Digitized spiral drawing patterns reflecting tremor, micro-scale path deviations, and rigidity.
3. **Bulbar / Cranial Motor Control:** Facial expression video landmark dynamics reflecting hypomimia (masked facies), reduced blink frequency, and asymmetric voluntary smile velocity.

```text
+-------------------+      +-------------------+      +-------------------+
|  FINGER TAPPING   |      |   SHAPE DRAWING   |      | FACIAL EXPRESSION |
|  17 Kinematic     |      |   224x224 RGB     |      | 3D Facial Marker  |
|  Engineered Feats |      |   Cropped Spiral  |      | Dynamic Trajectory|
+-------------------+      +-------------------+      +-------------------+
          │                          │                          │
          ▼                          ▼                          ▼
+-------------------+      +-------------------+      +-------------------+
|   RANDOM FOREST   |      |  EFFICIENTNET-B0  |      |   1D-CNN / MLP    |
|   ENSEMBLE        |      |  CONV BACKBONE    |      |  TEMPORAL ENCODER |
+-------------------+      +-------------------+      +-------------------+
          │                          │                          │
          ├──────────────────────────┼──────────────────────────┤
          │ (Latent Embeddings or Calibrated Probabilities)     │
          ▼                          ▼                          ▼
+─────────────────────────────────────────────────────────────────────────+
|                       MULTIMODAL FUSION SUBSYSTEM                       |
|                                                                         |
|  Strategy A (Primary): Gated Uncertainty-Weighted Late Fusion           |
|  Strategy B (Full Tri-Modal): Concatenated Latent Representation MLP    |
+─────────────────────────────────────────────────────────────────────────+
                                     │
                                     ▼
                   [ Calibrated Screening Risk P(PD) ]
                   [ Explainability Outputs & Heatmaps]
```

---

## 2. Modality A: Finger Tapping Model

### 2.1 Theoretical Rationale
Finger tapping assessment evaluates MDS-UPDRS Item 3.4. In clinical evaluation, clinicians look for tapping speed, amplitude decay over 10 taps, and irregular rhythm. Deep end-to-end models (such as raw video 3D-CNNs) on small clinical cohorts suffer from heavy overfitting on background visual noise. Therefore, a **two-stage hybrid architecture** (MediaPipe landmark tracking -> domain-engineered kinematic feature vector -> regularized ensemble) is selected.

### 2.2 Feature Representation (17-D Vector)
Extracted by `features/tapping.py` from 50 Hz resampled signals:
1. `n_taps`: Total number of prominent peaks detected.
2. `duration`: Total duration between first and final tap peak (s).
3. `rate`: Mean tapping rate ($\text{taps} / \text{duration}$, Hz).
4. `iti_mean`: Mean inter-tap interval (s).
5. `iti_min`: Minimum inter-tap interval (s).
6. `iti_max`: Maximum inter-tap interval (s).
7. `iti_cv`: Coefficient of variation of inter-tap intervals ($\sigma / \mu$).
8. `amp_mean`: Mean peak-to-valley amplitude (normalized hand-size units).
9. `amp_max`: Maximum peak-to-valley amplitude.
10. `amp_min`: Minimum peak-to-valley amplitude.
11. `amp_cv`: Coefficient of variation of amplitudes ($\sigma / \mu$).
12. `decrement_pct`: Percentage decrement between first 3 taps and final 3 taps:
    $$\text{dec} = \max\left(0, \frac{\bar{A}_{\text{first}} - \bar{A}_{\text{last}}}{\bar{A}_{\text{first}}} \times 100\right)$$
13. `amp_slope`: Linear regression slope of amplitude decay across taps (% per tap).
14. `interruptions`: Count of tap intervals exceeding $1.5 \times \text{median(ITI)}$.
15. `longest_pause`: Duration of the single longest inter-tap interval (s).
16. `arrests`: Count of severe freezing episodes exceeding $2.0 \times \text{median(ITI)}$.
17. `onset_tap`: Tap index (1-based) where persistent amplitude decay begins.

### 2.3 Model Architecture: Balanced ExtraTrees Classifiers
- **Algorithm:** `sklearn.ensemble.ExtraTreesClassifier` (`class_weight="balanced"`, `n_estimators=300`, `min_samples_leaf=3`, `max_depth=5` screening / `6` severity)
- **Input:** $x \in \mathbb{R}^{15}$ (`SCREENING_FEATURE_NAMES`: 14 scale-invariant timing/rhythm/relative-amplitude features + `amp_ratio = amp_min / amp_max`, computed on the first 10 taps). Raw 2D `amp_mean/max/min` are excluded from ML inference to avoid camera-perspective domain shift.
- **Output:** Binary motor impairment screening score $P(\text{UPDRS} \ge 1)$ (identity-calibrated) and ordinal MDS-UPDRS 3.4 severity estimate $\hat{y} \in \{0, 1, 2, 3\}$.

---

## 3. Modality B: Shape Drawing Model

### 3.1 Theoretical Rationale
Parkinsonian dysgraphia and resting/action tremor introduce high-frequency directional fluctuations, jaggedness, and micro-scale spatial disruptions along spiral trajectories. A Convolutional Neural Network with pre-trained visual inductive biases provides robust spatial feature extraction without hand-crafting geometric curvature formulas.

### 3.2 Model Architecture: EfficientNet-B0 Transfer Learning
- **Backbone:** `torchvision.models.efficientnet_b0` pre-trained on ImageNet-1K.
- **Input Dimensions:** Tensor shape $(B, 3, 224, 224)$ normalized with ImageNet mean $(0.485, 0.456, 0.406)$ and standard deviation $(0.229, 0.224, 0.225)$.
- **Architecture Modifications:**
  - Original 1000-class classification head replaced:
    ```python
    model.classifier[1] = torch.nn.Linear(in_features=1280, out_features=1)
    ```
- **Loss Function:** Binary Cross-Entropy with Logits:
  $$\mathcal{L} = - \left( w_{\text{pos}} y \log \sigma(z) + (1 - y) \log (1 - \sigma(z)) \right)$$
  where $w_{\text{pos}} = (N - N_{\text{pos}}) / N_{\text{pos}}$ counterbalances class imbalance.
- **Explainability:** Grad-CAM applied to the final convolutional stage `features[-1]` (`Conv2dNormActivation`), extracting activation heatmaps indicating localized spatial tremor regions.

---

## 4. Modality C: Facial Expression Model (Planned)

### 4.1 Theoretical Rationale
Hypomimia is characterized by reduced spontaneous facial movements (masked facies), reduced spontaneous blink frequency ($< 10\text{ blinks/min}$ vs healthy $15–25\text{ blinks/min}$), and decreased dynamic range during voluntary expression.

### 4.2 Feature Representation
Client-side MediaPipe `FaceLandmarker` (478 3D landmarks) extracts:
1. **Blink Metrics (from Eye Aspect Ratio):**
   $$\text{EAR} = \frac{||p_2 - p_6|| + ||p_3 - p_5||}{2 ||p_1 - p_4||}$$
   Time-series thresholding identifies blink frequency, average blink duration (ms), and inter-blink intervals.
2. **Voluntary Mobility Metrics (from Mouth Aspect Ratio):**
   $$\text{MAR} = \frac{||m_2 - m_8|| + ||m_3 - m_7|| + ||m_4 - m_6||}{2 ||m_1 - m_5||}$$
   Calculates smile onset velocity $d(\text{MAR})/dt$ and maximum excursion amplitude.
3. **Resting Rigidity (Global Coordinate Variance):**
   Standard deviation of 3D facial mesh points during 3 seconds of neutral gaze:
   $$\sigma_{\text{face}} = \frac{1}{K} \sum_{k=1}^K \text{std}_t \left( \sqrt{x_{k,t}^2 + y_{k,t}^2 + z_{k,t}^2} \right)$$
4. **Hemifacial Asymmetry Index:**
   Displacement divergence between left and right facial quadrants during peak smile.

### 4.3 Model Architecture Options
- **Primary Option (Engineered Feature Classifier):** Gradient Boosted Classifier / Random Forest trained on the 12-dimensional facial dynamic summary vector.
- **Alternative Option (1D-CNN Sequence Encoder):** 3-layer 1D Temporal Convolutional Network over the EAR and MAR raw time-series.

---

## 5. Multimodal Fusion Engine Architecture

### 5.1 Strategy 1: Gated Uncertainty-Weighted Late Fusion (Operational Baseline)
When a session is executed, each modality $m \in \{\text{tap}, \text{draw}, \text{face}\}$ outputs a calibrated probability $p_m \in [0, 1]$ and a data quality confidence metric $q_m \in [0, 1]$.
The fused screening probability is computed as:
$$P_{\text{fused}} = \frac{\sum_{m \in M_{\text{active}}} w_m \cdot q_m \cdot p_m}{\sum_{m \in M_{\text{active}}} w_m \cdot q_m}$$
where prior modality weights are initialized to:
- $w_{\text{tap}} = 0.40$ (Kinematic motor speed and decay)
- $w_{\text{draw}} = 0.35$ (Fine-motor tremor and dysgraphia)
- $w_{\text{face}} = 0.25$ (Bulbar/facial hypomimia)

### 5.2 Strategy 2: Intermediate Latent Embedding Fusion (Full Tri-Modal Sessions)
For complete sessions with all three modalities present, modality backbones output dense latent feature embeddings:
- $e_{\text{tap}} \in \mathbb{R}^{32}$ (from penultimate layer or feature projection)
- $e_{\text{draw}} \in \mathbb{R}^{64}$ (from EfficientNet-B0 global average pooling layer)
- $e_{\text{face}} \in \mathbb{R}^{32}$ (from facial dynamic encoder)

The concatenated embedding $E = [e_{\text{tap}} \parallel e_{\text{draw}} \parallel e_{\text{face}}] \in \mathbb{R}^{128}$ passes through a multi-layer perceptron:
$$\text{Linear}(128 \to 64) \to \text{BatchNorm} \to \text{ReLU} \to \text{Dropout}(0.3) \to \text{Linear}(64 \to 1) \to \text{Sigmoid}$$

---

## 6. Model Lifecycle & Artifact Versioning

```text
[ Data Ingestion & Splitting ]
              │
              ▼
[ Deterministic Train Script ] ---> [ Experiment Seed Locked (42) ]
              │
              ▼
[ Stratified Group 5-Fold CV ] ---> [ Automated Zero-Leakage Check ]
              │
              ▼
[ Threshold Calibration ]     ---> [ Youden J Index Optimization ]
              │
              ▼
[ Atomic Artifact Serialization ]
  ├── Binary Weights: models/<modality>/<model_name>.<ext>
  └── Metadata Sidecar: models/<modality>/meta.json
              │
              ▼
[ FastAPI App Initialization ] ---> Checks .exists() on startup
                                   ├── If present -> Loads weights to memory
                                   └── If missing -> Sets trained: false (Graceful fallback)
```
