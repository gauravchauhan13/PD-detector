# Development Roadmap

## Parkinson's Motor Assessment Platform

## Current Implementation Status

Implemented and tested:

* repository audit and modular project refactoring
* reusable UCI parser with schema validation and failed-file reporting
* drawing trajectory features and dataset exploration summaries
* participant-aware logistic-regression baseline trainer and optional predictor
* OpenCV/MediaPipe landmark adapter and browser webcam integration
* timestamp-aware tapping detection, filtering, derivatives, decrement, rhythm, and hesitation features
* tracking quality classification with poor-quality rejection
* Plotly tapping visualizations
* left/right and complete-assessment input workflows
* anonymous session storage, CSV/JSON exports, and PDF reports
* automated tests for the implemented slices

Remaining evidence-dependent work:

* run the full UCI download/exploration/model training against locally available data
* verify live MediaPipe capture on physical webcam hardware
* validate model performance on a real participant-held-out dataset
* add broader browser end-to-end tests

---

# 1. Development Strategy

Development shall follow:

**Data correctness → measurement correctness → feature correctness → ML → dashboard → integration → reporting**

Do not begin with severity classification.

The measurement pipeline must work first.

---

# 2. Priority Levels

### P0 — Critical

Required for MVP.

### P1 — Important

Required for a strong complete prototype.

### P2 — Enhancement

Can follow MVP.

---

# 3. Phase 0 — Repository Audit

**Priority:** P0

Tasks:

* inspect repository
* inspect `PD_detector(3).ipynb`
* inventory datasets
* identify reusable code
* identify dead/incomplete code
* inspect Python environment
* identify dependency versions

Current known notebook functionality includes:

* UCI Spiral download
* UCI extraction
* participant file discovery
* raw parsing
* control/Parkinson labeling
* combined CSV generation
* NewHandPD download/inventory attempts
* dataset validation
* column standardization

Deliverable:

Repository audit summary.

Definition of Done:

Agent can clearly identify what already works and what still needs implementation.

---

# 4. Phase 1 — Project Refactoring

**Priority:** P0

Create:

* project modules
* configuration
* requirements
* test structure
* data directories
* model directory

Move notebook experiments into an appropriate `notebooks/` directory without destroying the original.

Definition of Done:

Project imports successfully.

---

# 5. Phase 2 — UCI Dataset Pipeline

**Priority:** P0

Refactor existing notebook logic.

Tasks:

* download handling
* extraction
* parser
* schema validation
* participant IDs
* diagnosis labels
* combined dataset
* test segmentation
* processed dataset output

Add automated tests for parser behavior.

Definition of Done:

Dataset can be reproduced without relying on manually executing scattered notebook cells.

---

# 6. Phase 3 — Drawing Exploratory Analysis

**Priority:** P0

Analyze:

* participants
* diagnosis balance
* test IDs
* sequence lengths
* sampling intervals
* missing values
* pressure
* grip angle
* trajectory structure

Determine which test IDs correspond to useful drawing tasks.

Definition of Done:

Dataset characteristics are documented and verified.

---

# 7. Phase 4 — Drawing Feature Extraction

**Priority:** P0

Implement features justified by available data.

Start with robust features:

* duration
* path length
* coordinate range
* velocity
* acceleration
* pauses
* pressure statistics
* grip-angle statistics

Then evaluate:

* curvature
* direction changes
* radial deviation
* smoothness
* spectral features

Every feature shall have:

* documented definition
* unit/normalization
* NaN handling
* unit test

Definition of Done:

One feature row can be generated per appropriate participant/test sample.

---

# 8. Phase 5 — Drawing ML Baseline

**Priority:** P0

Target from current UCI dataset:

```text
0 = Control
1 = Parkinson
```

Candidate models:

* Logistic Regression
* Random Forest
* SVM
* Gradient Boosting

Requirements:

* participant-aware split
* preprocessing pipeline
* baseline metrics
* confusion matrix
* reproducibility

Definition of Done:

At least one correctly evaluated baseline model exists and can be serialized.

Do not select a model purely from training accuracy.

---

# 9. Phase 6 — Webcam Layer

**Priority:** P0

Implement OpenCV webcam access.

Tasks:

* camera selection
* frame acquisition
* FPS calculation
* cleanup
* camera error handling

Definition of Done:

Local webcam stream operates without resource leaks.

If development hardware has no webcam, implementation is completed and explicitly marked for local validation.

---

# 10. Phase 7 — MediaPipe Hand Tracking

**Priority:** P0

Implement:

* hand detection
* landmark extraction
* handedness
* skeleton overlay

Track:

* wrist
* thumb tip
* index MCP
* index tip
* middle MCP

Definition of Done:

Landmarks can be extracted into a timestamped structured representation.

---

# 11. Phase 8 — Tapping Signal

**Priority:** P0

Implement:

* thumb-index distance
* hand-size reference
* normalized distance
* raw signal recording

Definition of Done:

A 10-second session produces a valid timestamped tapping signal.

---

# 12. Phase 9 — Signal Filtering

**Priority:** P0

Implement and test filtering.

Compare:

* moving average
* Savitzky-Golay
* Butterworth

Select a reasonable default based on signal characteristics.

Preserve raw signal.

Definition of Done:

Synthetic noise is reduced without destroying tap cycles.

---

# 13. Phase 10 — Tap Detection

**Priority:** P0

Implement:

* peak detection
* minima detection
* complete cycles
* tap count
* rejection of tiny oscillations

Test with synthetic signals.

Definition of Done:

Detector correctly handles:

* periodic tapping
* noise
* decreasing amplitude
* pauses
* incomplete cycles

---

# 14. Phase 11 — Basic Tapping Features

**Priority:** P0

Implement:

* tap count
* frequency
* individual amplitudes
* mean amplitude
* median amplitude
* min/max amplitude
* amplitude SD
* amplitude CV

Definition of Done:

Features match expected synthetic values within reasonable numerical tolerance.

---

# 15. Phase 12 — Velocity & Acceleration

**Priority:** P0

Implement derivatives using timestamps.

Features:

* mean velocity
* peak velocity
* mean acceleration
* peak acceleration
* RMS acceleration

Add protections for:

* duplicate timestamps
* dropped frames
* extreme spikes

Definition of Done:

Derivative calculations pass synthetic trajectory tests.

---

# 16. Phase 13 — Advanced Tapping Features

**Priority:** P1

Implement:

* amplitude decrement
* amplitude slope
* mean ITI
* ITI SD
* ITI CV
* hesitation count
* longest pause

Definition of Done:

Synthetic decrement and hesitation signals produce expected behavior.

---

# 17. Phase 14 — Tracking Quality

**Priority:** P0

Implement:

* detection percentage
* missing frames
* effective FPS
* valid taps
* signal continuity

Quality categories:

* Good
* Acceptable
* Poor

Definition of Done:

Poor recordings are rejected before interpretation.

---

# 18. Phase 15 — Finger-Tapping UI

**Priority:** P0

Build Streamlit interface.

Include:

* camera
* hand selection
* countdown
* timer
* recording state
* live tracking
* result metrics

Definition of Done:

User can complete one tapping assessment from UI start to result.

---

# 19. Phase 16 — Tapping Visualization

**Priority:** P1

Implement Plotly graphs:

* amplitude vs time
* detected taps
* tap amplitude vs tap number
* velocity
* acceleration
* ITI

Definition of Done:

All graphs correctly correspond to stored session data.

---

# 20. Phase 17 — Left/Right Assessment

**Priority:** P1

Support:

* left test
* right test
* independent storage
* side-by-side comparison

Definition of Done:

Both tests can exist within one session without overwriting one another.

---

# 21. Phase 18 — Shape Drawing Dashboard

**Priority:** P0

Integrate:

* dataset/sample selection or supported drawing input
* trajectory visualization
* extracted features
* model prediction

Definition of Done:

Drawing model can be used without opening the development notebook.

---

# 22. Phase 19 — Complete Assessment

**Priority:** P1

Workflow:

```text
Create Session
→ Left Tapping
→ Right Tapping
→ Shape Drawing
→ Results
```

Definition of Done:

One session contains all available assessments.

---

# 23. Phase 20 — Experimental Tapping Estimator

**Priority:** P2 until valid labels exist

Implement architecture for:

* rule-based experimental mode
* future ML model

Do not call arbitrary thresholds official MDS-UPDRS scoring.

Definition of Done:

Experimental interpretation is clearly separated from objective measurements.

---

# 24. Phase 21 — MDS-UPDRS-Oriented Model

**Priority:** Future / dataset-dependent

Only begin when appropriate ground-truth labels exist.

Required labels:

participant-level or recording-level clinically meaningful tapping scores.

Potential target:

MDS-UPDRS Item 3.4, 0–4.

Definition of Done:

Not applicable until valid labeled data exists.

Never fabricate this dataset.

---

# 25. Phase 22 — Combined ML

**Priority:** Future

Requires participants with:

* tapping features
* drawing features
* aligned ground-truth labels

Do not average independent model outputs.

Definition of Done:

Combined model exists only when supported by aligned data.

---

# 26. Phase 23 — Session Storage

**Priority:** P1

Implement:

* unique session IDs
* metadata
* raw tapping CSV
* tapping features
* drawing features
* predictions

Definition of Done:

Sessions can be reopened/analyzed without rerunning raw tests where practical.

---

# 27. Phase 24 — Export

**Priority:** P1

Implement CSV export.

Then PDF report.

Report should contain:

* session ID
* test quality
* tapping metrics
* drawing metrics
* graphs
* predictions
* limitations/disclaimer

Definition of Done:

Report corresponds exactly to stored session results.

---

# 28. Phase 25 — Error Handling

**Priority:** P0

Test:

* no camera
* permission denied
* no hand
* wrong hand
* multiple hands
* low FPS
* missing frames
* insufficient taps
* invalid UCI file
* empty data
* missing model
* invalid image/input
* NaNs
* zero denominators

Definition of Done:

Expected failures produce understandable messages rather than application crashes.

---

# 29. Phase 26 — Testing

**Priority:** P0

Unit tests:

* distance
* normalization
* filtering
* velocity
* acceleration
* tap detection
* amplitude
* decrement
* ITI
* hesitation
* drawing parser
* drawing features
* model schema

Integration tests:

* raw tapping → features
* UCI raw file → drawing features
* features → model
* session → export

Definition of Done:

All automated tests pass.

---

# 30. Phase 27 — Documentation

**Priority:** P1

Complete:

* README
* SRS
* Architecture
* Implementation Plan
* feature definitions
* dataset documentation
* ML evaluation documentation
* limitations

Definition of Done:

A new developer can install and run the project from documentation alone.

---

# 31. Phase 28 — Final Validation

Run:

```bash
pytest
```

Then:

```bash
streamlit run app.py
```

Verify:

* imports
* dataset parser
* feature extraction
* model loading
* synthetic tapping
* dashboard startup
* exports
* errors

Physically test webcam locally where hardware exists.

---

# 32. Recommended Build Order

The recommended order is:

```text
Existing Dataset
      ↓
Drawing Parser
      ↓
Drawing Features
      ↓
Drawing Baseline Model
      ↓
Webcam
      ↓
MediaPipe
      ↓
Tapping Signal
      ↓
Tap Detection
      ↓
Amplitude
      ↓
Velocity
      ↓
Acceleration
      ↓
Decrement/Rhythm
      ↓
Tracking Quality
      ↓
Tapping UI
      ↓
Drawing UI
      ↓
Complete Assessment
      ↓
Storage
      ↓
Reports
      ↓
Optional Severity Models
```

---

# 33. MVP Definition

MVP requires:

* working UCI pipeline
* drawing feature extraction
* valid baseline drawing model
* webcam capture
* MediaPipe tracking
* tapping detection
* amplitude
* frequency
* velocity
* acceleration
* decrement
* rhythm
* tracking quality
* Streamlit UI
* left/right support
* drawing dashboard
* CSV storage
* tests

A combined Parkinson's diagnostic score is NOT required for MVP.

---

# 34. Final Definition of Done

The project is complete when:

1. Required P0 tasks work.
2. Tests pass.
3. Streamlit starts.
4. Dataset processing is reproducible.
5. Model evaluation avoids participant leakage.
6. Tapping calculations are verified.
7. Poor tracking is rejected.
8. Dashboard presents both assessments.
9. Results are saved.
10. Documentation matches actual implementation.
11. No unsupported clinical claim is presented.
12. Hardware-dependent untested functionality is explicitly identified.
