# Parkinson's Motor Assessment Platform: Complete Project Overview

## 1. Project Purpose

This repository contains a local research and educational platform for measuring two types of motor behavior:

1. **Finger tapping** captured from a webcam.
2. **Shape drawing** represented as digital trajectories such as the UCI Spiral dataset.

The platform measures movement objectively and presents research-oriented features. It does not diagnose Parkinson's disease, does not replace a qualified healthcare professional, and does not produce an official MDS-UPDRS score.

The central design rule is:

```text
Raw measurement -> signal processing -> feature extraction -> optional research model
```

Measurement code is kept separate from clinical interpretation and from optional machine-learning prediction.

## 2. Repository Map

```text
PD detector/
|
|-- app.py                         Streamlit user interface and orchestration
|-- config.py                      Central paths and tapping configuration
|-- requirements.txt               Python dependencies
|-- README.md                      Short project introduction
|-- RUNNING_GUIDE.md               Installation, operation, and troubleshooting
|-- FINGER_TAPPING_STUDY_GUIDE.md Deep technical study guide for tapping
|-- PROJECT_OVERVIEW.md            This whole-project reference
|-- REPOSITORY_AUDIT.md            Initial implementation audit
|-- srs.md                         Software requirements: what the system must do
|-- architechture.md               Technical architecture: how it is structured
|-- implementation_plan.md         Roadmap and implementation status
|-- PD_detector.ipynb              Preserved exploratory dataset notebook
|
|-- finger_tapping/                Webcam and motor-signal analysis
|-- shape_drawing/                 UCI trajectory processing and ML
|-- assessment/                    Session persistence and reports
|-- tests/                          Automated unit tests
|-- data/                           Local raw, processed, and session data
|-- models/                         Model assets, including MediaPipe's hand model
|-- .venv/                          Local Python environment, not source code
```

Generated caches such as `__pycache__` and `.pytest_cache` are intentionally excluded from the project cleanup and can always be recreated.

## 3. Application Flow

When the app starts, Streamlit creates an anonymous session ID and a `SessionStore`. The interface has these areas:

- **Home**: overview and entry point.
- **Finger Tapping**: live webcam or CSV-based tapping analysis.
- **Shape Drawing**: trajectory upload, feature extraction, exploration, and optional model prediction.
- **Complete Assessment**: independent left-hand, right-hand, and drawing inputs under one session.
- **Results**: stored artifacts, left/right comparison, downloads, and PDF report.
- **Settings**: technical measurement notes.

The application always displays the research/educational disclaimer.

## 4. Finger-Tapping Pipeline

### 4.1 Camera input

`streamlit-webrtc` sends browser video frames to the server. Each frame is converted to an OpenCV BGR image. The processor uses `time.perf_counter()` so timing is monotonic and does not assume a fixed FPS.

If WebRTC is unavailable, the application provides Streamlit's built-in camera capture as a fallback. CSV upload is also available for offline analysis.

### 4.2 Hand tracking

`finger_tapping/hand_tracker.py` supports:

- Older MediaPipe Solutions installations.
- Current MediaPipe Tasks installations.

The current environment uses the Tasks API and `models/hand_landmarker.task`. The model is downloaded from official MediaPipe storage if it is missing.

The tracker extracts all 21 landmarks. The important points are:

| Index | Name | Purpose |
|---:|---|---|
| 0 | Wrist | Hand-size reference |
| 4 | Thumb tip | Tapping distance |
| 5 | Index MCP | Structural landmark |
| 8 | Index tip | Tapping distance and trajectory |
| 9 | Middle MCP | Hand-size reference |

It also draws a skeleton on the camera frame.

### 4.3 Handedness

The user selects `Left` or `Right`. MediaPipe labels depend on whether the input image is mirrored. The current app defaults to the corrected mode for the project's selfie-camera orientation. The UI also exposes a raw-label mode for a different camera configuration.

The app displays the detected label and warns when it does not match the selected hand. Left and right processors are separate, so one hand does not overwrite the other.

### 4.4 Readiness and recording

The recording state is:

```text
WAITING FOR SELECTED HAND
        -> COUNTDOWN
        -> RECORDING
        -> RECORDING COMPLETE
```

The timer begins only after the selected hand is detected and the countdown completes. The default recording length is 10 seconds. Frames received after the limit are ignored so an open browser tab cannot inflate recording time or missing-frame counts.

### 4.5 Measurement

For thumb tip $T$ and index tip $I$:

$$
D_{raw} = \sqrt{(I_x-T_x)^2 + (I_y-T_y)^2 + (I_z-T_z)^2}
$$

For wrist $W$ and middle MCP $M$:

$$
R_{hand} = \sqrt{(M_x-W_x)^2 + (M_y-W_y)^2 + (M_z-W_z)^2}
$$

The primary signal is:

$$
D_{normalized} = \frac{D_{raw}}{R_{hand}}
$$

These are MediaPipe landmark-space values, not centimeters. Physical calibration is not currently enabled.

### 4.6 Raw signal storage

Each valid row records timestamps, frame number, frame dimensions, handedness, important landmark coordinates, raw distance, normalized distance, and `tracking_valid`. After analysis, filtered distance, index velocity, and index acceleration are added to the stored CSV.

### 4.7 Filtering

`finger_tapping/filters.py` supports moving-average, Savitzky-Golay, and Butterworth filtering. The dashboard uses a moving average by default because it is simple and predictable. The raw signal is retained for inspection.

### 4.8 Tap detection

`finger_tapping/tap_detector.py` searches for local minima of the normalized distance using `scipy.signal.find_peaks` on the negative signal. A minimum interval rejects duplicate detections caused by jitter. Edge events without a complete surrounding cycle are not treated as reliable taps.

A tap amplitude is approximately:

$$
A_{tap} = D_{open} - D_{close}
$$

The detector returns tap indices, tap times, and per-tap amplitudes.

### 4.9 Feature extraction

`finger_tapping/feature_extractor.py` returns a feature dictionary containing:

- Tap count and tap frequency.
- Mean, median, minimum, maximum, standard deviation, and CV of amplitude.
- Amplitude decrement percentage and linear amplitude slope.
- Mean, median, peak, and standard deviation of velocity.
- Mean, peak, RMS, and standard deviation of acceleration.
- Mean, median, standard deviation, and CV of ITI.
- Hesitation count, longest pause, and hesitation timestamps.
- Tap amplitudes and tap times.
- Hand identity and quality fields when saved by the UI.

When index coordinates are available, vector velocity and acceleration use actual timestamps:

$$
|v| = \sqrt{v_x^2+v_y^2+v_z^2}
$$

### 4.10 Quality gate

`finger_tapping/quality.py` evaluates:

- Valid frames.
- Expected frames and missing frames.
- Detection percentage.
- Effective FPS.
- Signal continuity.
- Signal range and variance.
- Valid tap count.

The result is `GOOD`, `ACCEPTABLE`, or `POOR`. Poor recordings are rejected with a repeat-test message. Quality failure is not treated as a disease result.

### 4.11 Visualizations

The dashboard displays:

- Raw and filtered normalized distance over time.
- Detected tapping events.
- Tap amplitude by tap number with trend line.
- Velocity over time.
- Acceleration over time.
- Inter-tap intervals.

## 5. Left and Right Assessment Storage

Each Streamlit session receives an anonymous ID. A successful hand-specific analysis writes:

```text
data/sessions/<session_id>/
|-- metadata.json
|-- left_tapping_raw.csv
|-- left_tapping_features.json
|-- right_tapping_raw.csv
|-- right_tapping_features.json
|-- drawing_features.json
```

Left and right files are independent. The Results page reports whether each side is saved and shows a descriptive comparison table. The application does not average the sides into a clinical score.

## 6. Shape-Drawing Pipeline

### 6.1 Dataset parser

`shape_drawing/dataset.py` extracts the reusable part of the original notebook. It reads headerless semicolon-delimited UCI files with:

```text
x, y, z, pressure, grip_angle, timestamp, test_id
```

It adds:

- `participant_id` from the filename.
- `diagnosis`, where the known dataset convention is 0 for Control and 1 for Parkinson.
- `source_file` for traceability.

Malformed files are reported as failures instead of crashing the complete import.

### 6.2 Feature extraction

`shape_drawing/feature_extractor.py` calculates supported trajectory features:

- Sample count and duration.
- Path length.
- X and Y coordinate range.
- Mean and standard deviation of velocity.
- Mean and standard deviation of acceleration.
- Pause count.
- Pressure statistics when pressure exists.
- Grip-angle statistics when grip angle exists.

Timestamp scaling is handled conservatively for the observed UCI integer timestamps. Invalid or degenerate trajectories raise clear errors.

### 6.3 Dataset exploration

`shape_drawing/exploration.py` summarizes row count, participants, tests, diagnosis counts, missing values, sequence lengths, and timestamp intervals.

### 6.4 Machine learning

`shape_drawing/training.py` provides a Logistic Regression baseline with scaling and a participant-aware `GroupShuffleSplit`. It prevents rows from the same participant appearing in both training and test partitions.

`shape_drawing/predictor.py` loads an optional serialized model and labels its output as experimental. No model is bundled without verified local training data.

## 7. Session and Reporting Services

`assessment/session.py` creates anonymous session IDs and stores raw data separately from extracted feature JSON. It provides left/right lookup methods so assessments can be reopened.

`assessment/report.py` creates a PDF from saved feature artifacts. The report includes the session ID, measurements, limitations, and the non-diagnostic disclaimer.

## 8. Configuration

`config.py` owns repository-relative paths and important tapping defaults:

- Test duration.
- Countdown duration.
- Minimum tap interval.
- Hesitation multiplier.
- Smoothing window.
- MediaPipe confidence thresholds.
- Random seed.

Changing these values changes behavior globally and keeps thresholds out of scattered UI code.

## 9. Testing Strategy

The `tests/` directory contains unit tests for:

- UCI parsing and malformed files.
- Drawing features and dataset exploration.
- Participant-aware model splitting.
- Optional predictor output.
- Tapping distance and normalization.
- Timestamp-aware derivatives.
- Periodic, decrementing, and noisy tapping signals.
- Filtering.
- Quality classification.
- Session persistence.
- PDF reports.

Run:

```powershell
.venv\Scripts\python.exe -m pytest -q
```

The verified suite currently contains 22 passing tests.

## 10. Known Limitations

- Physical camera behavior depends on browser permissions, lighting, camera quality, and frame delivery.
- The development environment cannot prove every user's webcam behavior.
- UCI data and a trained drawing model are not bundled.
- MediaPipe coordinates are not calibrated physical measurements.
- The current tap detector is a research baseline, not a clinically validated algorithm.
- No tapping severity labels or official MDS-UPDRS targets exist in the project.
- Combined tapping/drawing prediction is intentionally not enabled.
- NewHandPD is not automatically processed unless its file format is verified.

## 11. Safe Interpretation

The application can report objective observations such as normalized amplitude, speed, acceleration, rhythm, and tracking quality. These observations should be studied as experimental measurements. They must not be converted into a diagnosis, a disease stage, or an official clinical score without validated data, clinical protocol, and appropriate review.
