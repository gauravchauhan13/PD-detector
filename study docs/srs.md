# Software Requirements Specification (SRS)

## Parkinson's Motor Assessment Platform

**Version:** 1.0
**Project Type:** AI/ML + Computer Vision + Biomedical Motor Analysis
**Primary Interface:** Streamlit Web Application
**Status:** Research/Educational Prototype

---

# 1. Introduction

## 1.1 Purpose

This document defines the software requirements for an AI-assisted motor-assessment platform designed to analyze motor characteristics associated with Parkinsonian impairment using two complementary tasks:

1. Finger Tapping Assessment
2. Shape Drawing Assessment

The application will combine webcam-based MediaPipe hand tracking, digital motor-signal analysis, shape-drawing analysis, and machine-learning models within a unified dashboard.

The system is intended for research, academic experimentation, and prototype development.

It is not intended to provide a clinical diagnosis of Parkinson's disease.

---

# 2. Problem Statement

Parkinson's disease can affect voluntary movement characteristics such as:

* movement speed
* movement amplitude
* movement consistency
* repetitive movement rhythm
* progressive reduction in movement
* fine motor control
* drawing smoothness

Traditional assessment requires observation by trained healthcare professionals.

The objective of this project is to investigate whether inexpensive digital tools such as webcams and drawing trajectories can quantify relevant motor characteristics.

The proposed platform provides two assessments:

### Finger Tapping

A webcam and MediaPipe Hands track repetitive thumb-index tapping.

### Shape Drawing

Digitized spiral or other supported drawing trajectories are analyzed using machine-learning and signal-processing techniques.

---

# 3. Project Objectives

The system shall:

1. Track finger movements using a standard webcam.
2. Detect thumb-index tapping using MediaPipe.
3. Measure tapping amplitude.
4. Measure tapping frequency.
5. Calculate index-finger velocity.
6. Calculate index-finger acceleration.
7. Measure amplitude decrement.
8. Analyze tapping rhythm.
9. Detect hesitations and interruptions.
10. Support left- and right-hand testing.
11. Analyze digitized shape drawings.
12. Process the existing UCI Spiral dataset.
13. Support the existing NewHandPD data pipeline where available.
14. Extract drawing-based motor features.
15. Train/evaluate appropriate ML models when valid labels are available.
16. Display results through a Streamlit dashboard.
17. Store test results for research analysis.
18. Generate research-oriented reports.
19. Preserve data quality indicators.
20. Keep experimental predictions separate from clinical diagnosis.

---

# 4. Target Users

## 4.1 Primary Users

* Students
* Researchers
* Academic project teams
* Machine-learning developers
* Computer-vision researchers
* Biomedical engineering researchers

## 4.2 Secondary Users

Subject to appropriate supervision and validation:

* clinicians conducting research
* physiotherapy researchers
* neurological research teams

---

# 5. System Scope

The application contains three logical layers.

## 5.1 Finger Tapping Module

Uses:

Webcam → OpenCV → MediaPipe → signal processing → feature extraction → research-oriented assessment.

## 5.2 Shape Drawing Module

Uses:

Drawing trajectory/dataset → preprocessing → feature extraction → ML model → research prediction.

## 5.3 Unified Assessment Dashboard

Displays results from both modules and allows comparison without automatically treating them as a clinically validated combined diagnostic score.

---

# 6. Existing Project Assets

The project currently contains:

`PD_detector(3).ipynb`

The notebook currently provides dataset preparation functionality.

It includes support for:

### UCI Parkinson Disease Spiral Drawings Using Digitized Graphics Tablet

The current parser handles:

* x coordinate
* y coordinate
* z
* pressure
* grip angle
* timestamp
* test ID
* participant ID
* diagnosis

Diagnosis currently uses:

* 0 = Control
* 1 = Parkinson

The notebook also contains:

* dataset downloading
* ZIP extraction
* participant file discovery
* raw UCI parsing
* participant labeling
* combined CSV generation
* dataset validation
* column normalization

It additionally attempts to acquire/inventory NewHandPD files.

The current notebook must be treated as a starting dataset pipeline rather than a completed production application.

---

# 7. Functional Requirements

## FR-01 Camera Access

The system shall access a webcam through OpenCV.

The system shall gracefully handle unavailable cameras and denied permissions.

---

## FR-02 Hand Detection

The system shall detect hands using MediaPipe.

The system shall obtain the 21 MediaPipe hand landmarks.

---

## FR-03 Important Landmarks

At minimum, the system shall track:

* Wrist — Landmark 0
* Thumb Tip — Landmark 4
* Index MCP — Landmark 5
* Index Tip — Landmark 8
* Middle MCP — Landmark 9

---

## FR-04 Handedness

The application shall identify whether the tracked hand is:

* Left
* Right

The user shall be able to perform separate left- and right-hand tests.

---

## FR-05 Finger-Tapping Signal

The system shall calculate thumb-index distance over time.

Primary signal:

D(t) = distance(IndexTip, ThumbTip)

The system may support both 2D and 3D representations.

---

## FR-06 Amplitude Normalization

MediaPipe normalized coordinates shall NOT automatically be interpreted as centimeters.

The default tapping signal shall be normalized relative to hand size.

A suitable reference is:

distance(Wrist, Middle MCP)

Normalized amplitude:

ThumbIndexDistance / HandReferenceDistance

---

## FR-07 Optional Physical Calibration

The system should provide an optional calibration mechanism if centimeter measurements are required.

Physical measurements shall be clearly distinguished from normalized measurements.

---

## FR-08 Tapping Test

Default test duration:

10 seconds.

Workflow:

Ready → Countdown → Recording → Processing → Results.

Test duration shall be configurable.

---

## FR-09 Tap Detection

The system shall detect complete tapping cycles.

Approximate cycle:

Open → Closing → Contact → Opening → Open

Noise movements shall not automatically count as taps.

---

## FR-10 Tap Count

The system shall calculate total valid taps.

---

## FR-11 Tap Frequency

The system shall calculate:

Tap Frequency = Valid Taps / Valid Recording Duration

Unit:

taps/second.

---

## FR-12 Tap Amplitude

The system shall calculate amplitude for individual tapping cycles.

Summary features shall include:

* mean amplitude
* median amplitude
* minimum amplitude
* maximum amplitude
* amplitude standard deviation
* amplitude coefficient of variation

---

## FR-13 Velocity

The system shall calculate index-finger velocity using actual timestamps.

Required outputs:

* mean velocity
* peak velocity

---

## FR-14 Acceleration

The system shall calculate acceleration from velocity.

Required outputs:

* mean acceleration
* peak acceleration
* RMS acceleration

---

## FR-15 Amplitude Decrement

The system shall measure whether tapping amplitude changes over repeated taps.

Required methods should include:

* early-vs-late amplitude comparison
* tap amplitude regression slope

Required outputs:

* amplitude decrement percentage
* amplitude slope

---

## FR-16 Rhythm

The system shall calculate inter-tap intervals.

Required outputs:

* mean ITI
* median ITI
* ITI standard deviation
* ITI coefficient of variation

---

## FR-17 Hesitation Detection

The system shall identify unusually long pauses between taps.

Required outputs:

* hesitation count
* longest pause
* pause timestamps

---

## FR-18 Signal Filtering

The system shall provide appropriate noise filtering.

Potential methods include:

* moving average
* Savitzky-Golay
* Butterworth low-pass filter

Raw signals must remain available.

---

## FR-19 Tracking Quality

The system shall calculate tracking quality.

Possible inputs include:

* valid tracked frames
* missing frames
* FPS
* signal continuity
* number of valid taps

Quality shall be classified approximately as:

* Good
* Acceptable
* Poor

Poor recordings shall not produce misleading severity estimates.

---

# 8. Shape Drawing Requirements

## FR-20 UCI Dataset Support

The application shall preserve support for the UCI Spiral dataset currently implemented in `PD_detector(3).ipynb`.

---

## FR-21 UCI Fields

The system shall preserve relevant raw fields:

* x
* y
* z
* pressure
* grip_angle
* timestamp
* test_id
* participant_id
* diagnosis

---

## FR-22 NewHandPD

The architecture shall support NewHandPD where valid dataset files and documented formats are available.

---

## FR-23 Drawing Preprocessing

The system shall implement preprocessing appropriate to the actual drawing representation.

Trajectory data shall not unnecessarily be converted into images if useful time-series information would be lost.

---

## FR-24 Drawing Features

Where supported by the available data, drawing analysis should investigate features including:

* drawing duration
* path length
* drawing velocity
* drawing acceleration
* velocity variability
* acceleration variability
* pressure characteristics
* grip-angle characteristics
* curvature
* direction changes
* smoothness
* radial deviation
* drawing irregularity
* tremor-related frequency characteristics

Only valid, computable features shall be used.

---

## FR-25 Spiral Analysis

For spiral trajectories, the system should support comparison against a reference or estimated spiral where methodologically appropriate.

Potential outputs include:

* radial deviation
* path error
* trajectory smoothness
* drawing consistency

---

# 9. Machine-Learning Requirements

## FR-26 Shape Drawing Model

The system shall support training and evaluation of a drawing classification model using valid labels from the dataset.

The existing UCI diagnosis labels are:

0 = Control
1 = Parkinson

---

## FR-27 Finger-Tapping Model

The architecture shall support a future finger-tapping model.

Possible feature inputs include:

* tapping frequency
* tapping amplitude
* amplitude variability
* amplitude decrement
* velocity
* acceleration
* rhythm variability
* hesitation count

A severity model shall only be trained when suitable ground-truth labels exist.

---

## FR-28 MDS-UPDRS Context

MDS-UPDRS Part III Item 3.4 may be used as a conceptual reference for finger-tapping assessment.

The software shall NOT treat arbitrary centimeter thresholds as official MDS-UPDRS scoring criteria.

If appropriately labeled data becomes available, the architecture may support prediction of research-oriented scores:

0–4.

Such outputs shall be identified as experimental unless clinically validated.

---

## FR-29 Experimental Thresholds

The application may support manually configured experimental thresholds.

These shall be explicitly labeled:

"Experimental Rule-Based Estimate."

---

## FR-30 Combined Model

The architecture shall permit future combination of drawing and tapping features.

The initial application shall NOT arbitrarily calculate:

50% tapping + 50% drawing

or another unsupported weighting.

---

# 10. Dataset Splitting

Participant leakage shall be prevented.

Where multiple observations belong to the same participant, training and testing shall be split by participant.

Suitable techniques include:

* GroupShuffleSplit
* GroupKFold

---

# 11. ML Evaluation

Classification models should report:

* accuracy
* balanced accuracy
* precision
* recall
* macro F1
* confusion matrix

Where ordinal severity labels are used, MAE may additionally be reported.

---

# 12. Dashboard Requirements

The dashboard shall contain:

## Home

Overview and assessment launch controls.

## Finger Tapping

Live camera and tapping assessment.

## Shape Drawing

Drawing analysis.

## Complete Assessment

Combined workflow.

## Results

Results and visualization.

## Settings

Experimental and technical configuration.

---

# 13. Finger-Tapping Dashboard Metrics

Display:

* hand
* recording time
* FPS
* tracking quality
* tap count
* tap frequency
* mean amplitude
* amplitude decrement
* peak velocity
* peak acceleration
* rhythm variability
* hesitations

---

# 14. Required Tapping Visualizations

Provide:

1. Amplitude vs Time
2. Tap Amplitude vs Tap Number
3. Velocity vs Time
4. Acceleration vs Time
5. Inter-Tap Interval
6. Left vs Right comparison where available

Use Plotly where appropriate.

---

# 15. Drawing Dashboard

Display:

* participant/test identifier
* drawing trajectory
* processed trajectory
* relevant drawing features
* model prediction
* model probability/confidence only when valid
* appropriate visualizations

---

# 16. Complete Assessment

Workflow:

Session Creation

→ Left Finger Tapping

→ Right Finger Tapping

→ Shape Drawing

→ Feature Extraction

→ Individual Results

→ Final Research Dashboard

→ Export

---

# 17. Data Storage

Each assessment shall receive a unique:

`session_id`

An anonymous participant identifier may optionally be used.

---

# 18. Tapping Raw Data

Store:

* session ID
* participant ID
* timestamp
* frame
* handedness
* thumb coordinates
* index coordinates
* raw distance
* normalized distance
* filtered distance
* velocity
* acceleration

---

# 19. Drawing Data

Preserve dataset-compatible drawing information including:

* x
* y
* z where available
* pressure
* grip angle
* timestamp
* test ID
* participant ID
* diagnosis where available

---

# 20. Feature Data

Store extracted features separately from raw signals.

This permits reproducible ML training.

---

# 21. Export Requirements

The system shall support CSV export.

The system should support a research-oriented PDF report.

---

# 22. Non-Functional Requirements

## NFR-01 Performance

Live hand tracking should operate interactively on typical modern hardware.

## NFR-02 Reliability

Invalid input shall not crash the application.

## NFR-03 Maintainability

Computer vision, signal processing, ML, UI, storage, and reporting shall be separated into modules.

## NFR-04 Reproducibility

ML training shall use deterministic random seeds where appropriate.

## NFR-05 Explainability

Important calculated features shall be visible rather than exposing only a final classification.

## NFR-06 Privacy

The application shall not require personally identifying information.

## NFR-07 Portability

Primary development target:

Python on Windows/Linux/macOS where dependencies permit.

## NFR-08 Usability

The dashboard shall provide clear instructions and test status.

---

# 23. Constraints

The project is constrained by:

* consumer webcam quality
* MediaPipe landmark accuracy
* camera perspective
* lighting
* frame rate
* dataset size
* dataset labeling
* participant variability
* absence of clinical validation
* availability of finger-tapping ground-truth labels

---

# 24. Safety Requirement

The interface shall display:

"This application is a research and educational prototype. It does not diagnose Parkinson's disease and does not replace evaluation by a qualified healthcare professional."

---

# 25. Acceptance Criteria

The project is considered functionally complete when:

1. The application launches successfully.
2. The UCI dataset pipeline operates correctly.
3. Drawing features can be extracted.
4. A drawing ML pipeline can be trained/evaluated when valid data is available.
5. Webcam capture works on supported local hardware.
6. MediaPipe detects the hand.
7. Thumb and index landmarks are tracked.
8. Tapping cycles are detected.
9. Tap count is calculated.
10. Frequency is calculated.
11. Normalized amplitude is calculated.
12. Velocity is calculated.
13. Acceleration is calculated.
14. Amplitude decrement is calculated.
15. Rhythm variability is calculated.
16. Hesitations are detected.
17. Left/right tests are supported.
18. Tracking quality is evaluated.
19. Tapping graphs are generated.
20. Drawing analysis is available from the dashboard.
21. Session results can be saved.
22. CSV export works.
23. Automated tests pass.
24. Invalid inputs are handled gracefully.
25. Unsupported clinical claims are not presented as validated diagnoses.

---

# 26. Definition of Success

The final system shall provide a reproducible research pipeline:

**Finger Tapping**

Webcam → MediaPipe → Signal → Features → Analysis

**Shape Drawing**

Tablet/Drawing Data → Preprocessing → Features → ML Analysis

**Platform**

Both Assessments → Unified Dashboard → Research Report
