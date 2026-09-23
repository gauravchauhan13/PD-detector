# Technical Architecture & Design

## Parkinson's Motor Assessment Platform

---

# 1. Architecture Goals

The architecture shall prioritize:

1. Measurement correctness
2. Modular design
3. Reproducible signal processing
4. Prevention of ML data leakage
5. Separation between measurement and clinical interpretation
6. Easy experimentation
7. Testability
8. Extensibility

---

# 2. High-Level Architecture

```text
                         ┌─────────────────────┐
                         │   STREAMLIT UI      │
                         └──────────┬──────────┘
                                    │
                   ┌────────────────┴────────────────┐
                   │                                 │
                   ▼                                 ▼
        ┌─────────────────────┐           ┌────────────────────┐
        │ FINGER TAPPING      │           │ SHAPE DRAWING      │
        │ MODULE              │           │ MODULE             │
        └──────────┬──────────┘           └─────────┬──────────┘
                   │                                │
          Webcam / OpenCV                   UCI / NewHandPD
                   │                                │
             MediaPipe                         Parser
                   │                                │
             Landmarks                        Trajectory
                   │                                │
          Signal Processing                Preprocessing
                   │                                │
          Feature Extraction                Feature Extraction
                   │                                │
                   ▼                                ▼
          Tapping Predictor                 Drawing ML Model
                   │                                │
                   └──────────────┬─────────────────┘
                                  ▼
                         Assessment Layer
                                  │
                         Session / Reporting
                                  │
                                  ▼
                            CSV / PDF / UI
```

---

# 3. Technology Stack

## Language

Python 3.x

## UI

Streamlit

## Computer Vision

* OpenCV
* MediaPipe

## Numerical Processing

* NumPy
* SciPy
* Pandas

## Machine Learning

* scikit-learn
* joblib

## Visualization

Plotly

## Image Handling

Pillow/OpenCV where required

## Testing

pytest

---

# 4. Frontend Architecture

Streamlit shall initially act as both:

* presentation layer
* application orchestration layer

A separate REST backend is not required for the first prototype.

Business logic shall nevertheless remain outside `app.py`.

This allows future migration to:

Frontend → REST API → Python ML backend

without rewriting core analysis.

---

# 5. Application Layers

## Layer 1 — Presentation

Responsible for:

* navigation
* camera display
* controls
* metrics
* graphs
* reports

## Layer 2 — Assessment Services

Responsible for:

* starting/stopping sessions
* selecting hands
* coordinating tests
* storing session state

## Layer 3 — Signal Processing

Responsible for:

* filtering
* derivatives
* peak detection
* quality validation

## Layer 4 — Feature Extraction

Responsible for converting raw signals into ML/research features.

## Layer 5 — ML

Responsible for:

* model training
* model loading
* inference
* evaluation

## Layer 6 — Storage

Responsible for:

* raw signals
* processed data
* extracted features
* model artifacts
* session reports

---

# 6. Finger-Tapping Data Flow

```text
Webcam
   │
   ▼
OpenCV Frame
   │
   ▼
MediaPipe Hands
   │
   ▼
21 Landmarks
   │
   ├── Thumb Tip
   ├── Index Tip
   ├── Wrist
   └── Middle MCP
   │
   ▼
Thumb-Index Distance
   │
   ▼
Hand-Size Normalization
   │
   ▼
Timestamped Signal
   │
   ▼
Filtering
   │
   ▼
Tap Detection
   │
   ├── Peaks
   ├── Minima
   └── Tap Times
   │
   ▼
Feature Extraction
   │
   ├── Frequency
   ├── Amplitude
   ├── Velocity
   ├── Acceleration
   ├── Decrement
   ├── Rhythm
   └── Hesitations
   │
   ▼
Quality Validation
   │
   ▼
Dashboard / Model
```

---

# 7. Landmark Representation

Use a structured representation such as:

```python
LandmarkFrame:
    timestamp
    frame_number
    handedness

    thumb_tip
    index_tip
    wrist
    middle_mcp
```

Avoid passing arbitrary dictionaries throughout the code where typed structures improve reliability.

---

# 8. Distance Calculation

Primary raw distance:

D = sqrt((Ix-Tx)^2 + (Iy-Ty)^2)

Optional 3D:

D3 = sqrt(dx^2 + dy^2 + dz^2)

Primary normalized signal:

D_normalized = D / HandReference

where:

HandReference = distance(Wrist, MiddleMCP)

---

# 9. Derivative Pipeline

Do NOT calculate noisy derivatives directly from unprocessed coordinates unless needed for comparison.

Preferred pipeline:

```text
Raw Coordinates
      ↓
Quality Validation
      ↓
Appropriate Smoothing
      ↓
Position
      ↓
Numerical Derivative
      ↓
Velocity
      ↓
Optional Additional Smoothing
      ↓
Derivative
      ↓
Acceleration
```

Actual timestamps shall be used.

---

# 10. Tap Detector

Implement the detector as an independent component.

Suggested interface:

```python
detect_taps(
    timestamps,
    filtered_distance,
    config
)
```

Return:

* opening peaks
* closing minima
* tap timestamps
* cycle boundaries
* per-cycle amplitude
* quality indicators

Detection parameters shall live in configuration.

---

# 11. Shape-Drawing Architecture

The existing notebook currently provides the dataset ingestion foundation.

Current UCI raw schema:

```text
x
y
z
pressure
grip_angle
timestamp
test_id
participant_id
diagnosis
```

The production pipeline shall evolve into:

```text
Raw UCI Files
      ↓
Parser
      ↓
Validated Trajectory
      ↓
Test Segmentation
      ↓
Signal Cleaning
      ↓
Feature Extraction
      ↓
Participant-Aware Dataset
      ↓
ML Training
      ↓
Evaluation
      ↓
Serialized Model
      ↓
Dashboard Prediction
```

---

# 12. Drawing Feature Architecture

Create feature groups.

## Spatial Features

Examples:

* path length
* bounding dimensions
* radial deviation
* curvature
* direction changes

## Temporal Features

Examples:

* drawing duration
* velocity
* acceleration
* pauses

## Pressure Features

Where available:

* mean pressure
* pressure variation
* pressure range

## Grip Features

Where meaningful:

* grip-angle statistics
* grip-angle variability

## Frequency Features

Where sampling permits:

* PSD characteristics
* tremor-related spectral characteristics

Feature definitions shall be documented.

---

# 13. ML Architecture

Use three independent model concepts.

```text
DrawingModel
TappingModel
CombinedModel
```

## DrawingModel

Can be developed using existing UCI diagnosis labels.

## TappingModel

Must not be trained until suitable labels exist.

## CombinedModel

Must remain disabled until a dataset exists containing aligned tapping + drawing + target labels for the same participants.

---

# 14. ML Training Pipeline

```text
Raw Data
   ↓
Participant Identification
   ↓
Feature Extraction
   ↓
Feature Validation
   ↓
Grouped Train/Test Split
   ↓
Preprocessing Pipeline
   ↓
Model Training
   ↓
Evaluation
   ↓
Model Selection
   ↓
Serialization
```

Use scikit-learn `Pipeline` where preprocessing must remain identical between training and inference.

---

# 15. Leakage Prevention

Never randomly split individual trajectory rows.

Never allow portions of the same participant's data into both training and test sets.

Use participant ID as grouping information.

Possible tools:

* GroupShuffleSplit
* GroupKFold
* StratifiedGroupKFold where appropriate

---

# 16. Model Artifacts

Store model artifacts under:

```text
models/
```

Example:

```text
models/
├── drawing_model.joblib
├── drawing_preprocessor.joblib
├── feature_schema.json
└── model_metadata.json
```

Metadata should contain:

* model type
* expected features
* training date
* dataset
* evaluation metrics
* random seed
* version

---

# 17. Storage Architecture

Initial prototype:

Filesystem + CSV/JSON.

A database is not required initially.

Structure:

```text
data/
├── raw/
│   ├── uci_spiral/
│   └── newhandpd/
│
├── processed/
│   ├── drawing/
│   └── tapping/
│
└── sessions/
```

---

# 18. Session Structure

Example:

```text
sessions/
└── SESSION_ID/
    ├── metadata.json
    ├── left_tapping_raw.csv
    ├── left_tapping_features.json
    ├── right_tapping_raw.csv
    ├── right_tapping_features.json
    ├── drawing_features.json
    └── report.pdf
```

---

# 19. Recommended Folder Structure

```text
parkinson_motor_assessment/
│
├── app.py
├── config.py
├── requirements.txt
├── README.md
├── SRS.md
├── ARCHITECTURE.md
├── IMPLEMENTATION_PLAN.md
│
├── ui/
│   ├── home.py
│   ├── finger_tapping.py
│   ├── shape_drawing.py
│   ├── complete_assessment.py
│   └── results.py
│
├── finger_tapping/
│   ├── camera.py
│   ├── hand_tracker.py
│   ├── signal_processing.py
│   ├── tap_detector.py
│   ├── feature_extractor.py
│   ├── quality.py
│   └── predictor.py
│
├── shape_drawing/
│   ├── dataset.py
│   ├── preprocessing.py
│   ├── feature_extractor.py
│   ├── training.py
│   └── predictor.py
│
├── assessment/
│   ├── session.py
│   ├── comparison.py
│   └── report.py
│
├── models/
│
├── data/
│   ├── raw/
│   ├── processed/
│   └── sessions/
│
├── notebooks/
│   └── PD_detector.ipynb
│
└── tests/
```

---

# 20. Configuration Architecture

Place adjustable constants in:

`config.py`

Examples:

* test duration
* countdown duration
* MediaPipe confidence
* filter parameters
* peak prominence
* minimum tap interval
* quality thresholds
* paths
* experimental thresholds
* random seeds

Do not scatter magic values across modules.

---

# 21. Streamlit Navigation

Recommended navigation:

```text
Home

Assessment
 ├── Finger Tapping
 ├── Shape Drawing
 └── Complete Assessment

Analysis
 ├── Tapping Results
 ├── Drawing Results
 └── Left vs Right

Reports

Settings
```

---

# 22. Dashboard Data Flow

Streamlit session state shall maintain only active UI/session information.

Long-term results shall be persisted separately.

Avoid placing trained models or massive DataFrames repeatedly into UI state where unnecessary.

Cache stable resources such as model loading appropriately.

---

# 23. API Design

No external API is required for MVP.

Internal service interfaces should nevertheless be clean.

Examples:

```python
tracker.process_frame(frame)

tap_detector.detect(signal)

feature_extractor.extract(session)

drawing_analyzer.extract_features(data)

predictor.predict(features)

session_manager.save(result)

report_generator.generate(session)
```

This allows a REST API to be introduced later.

---

# 24. Future REST Architecture

Future deployment may use:

```text
Browser
   ↓
Frontend
   ↓
FastAPI
   ↓
Assessment Services
   ↓
ML / Signal Processing
   ↓
Database/Object Storage
```

This is not required for MVP.

---

# 25. Deployment

## MVP

Local execution:

```bash
streamlit run app.py
```

This is preferred because local webcam access is straightforward.

## Future

Possible deployment options:

* Docker
* local clinical/research workstation
* controlled server environment

Remote webcam handling must be specifically designed before cloud deployment.

---

# 26. Security and Privacy

Do not require:

* patient name
* phone number
* address
* government identifiers

Use anonymous IDs.

Do not automatically upload camera recordings.

Store only required motor-analysis data.

---

# 27. Error Handling

Each module shall raise meaningful errors.

Examples:

* CameraUnavailableError
* HandNotDetectedError
* InsufficientSignalError
* DatasetFormatError
* FeatureExtractionError
* ModelNotFoundError

UI code shall translate errors into understandable messages.

---

# 28. Logging

Use Python logging.

Log:

* startup
* configuration
* model loading
* session start/end
* data quality failures
* exceptions

Do not unnecessarily log sensitive raw information.

---

# 29. Testing Architecture

Three levels:

## Unit

Individual mathematical functions.

## Integration

Full tapping/drawing pipelines using test data.

## System

Streamlit startup and end-to-end workflows.

---

# 30. Key Architectural Rule

Keep these concepts independent:

```text
RAW MEASUREMENT
        ↓
FEATURE EXTRACTION
        ↓
MODEL PREDICTION
        ↓
INTERPRETATION
```

Do not embed clinical interpretation inside low-level signal-processing functions.

---

# 31. Final Architecture Principle

The platform must remain usable even if no severity model exists.

It should still provide meaningful objective measurements such as:

* amplitude
* frequency
* velocity
* acceleration
* decrement
* rhythm
* drawing features

This prevents the application from depending on unsupported classification logic.
