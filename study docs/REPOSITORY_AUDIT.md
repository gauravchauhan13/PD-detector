# Repository Audit

## Existing Components

- `PD_detector.ipynb` contains exploratory UCI Spiral acquisition, extraction, parsing, participant/diagnosis labeling, validation, column normalization, and NewHandPD inventory attempts.
- `srs.md`, `architechture.md`, and `implementation_plan.md` define the intended research platform, modular boundaries, participant-aware ML requirement, and build order.
- The environment provides Python 3.12 with NumPy, pandas, SciPy, scikit-learn, OpenCV, Streamlit, pytest, and related scientific packages.

## Reusable Components

- The notebook's seven-column semicolon-delimited UCI parser behavior was extracted into `shape_drawing/dataset.py`.
- Existing diagnosis convention is preserved: `0 = Control`, `1 = Parkinson`.
- The notebook remains unchanged as provenance and exploratory reference.

## Incomplete Components

- UCI download/extraction orchestration is not yet exposed as a production command.
- Drawing feature extraction currently covers robust spatial, temporal, pressure, and grip-angle statistics; curvature, radial deviation, and spectral analysis remain unimplemented.
- A participant-aware logistic-regression drawing baseline service now exists; no trained artifact is bundled because the UCI dataset is not present locally.
- Webcam and MediaPipe adapters are implemented but require local MediaPipe installation and physical hardware validation.
- Session persistence, complete left/right workflow, reports, and Plotly result views remain to be integrated.

## Missing Components

- Full Streamlit live-camera workflow.
- Model artifact metadata and a bundled trained model.
- Storage and export services.
- Broader integration/system tests.

## Technical Risks

- MediaPipe availability and camera permissions vary by machine.
- The UCI timestamp representation requires dataset-level verification; feature extraction uses a documented conservative scale heuristic.
- Existing notebook paths and outputs are Colab-specific and must not be used by application code.
- UCI diagnosis labels support drawing classification only; tapping severity and combined predictions remain unsupported without aligned labels.

## Implementation Phase To Start

Phase 1/2 and the first part of Phase 4/5: reusable UCI pipeline, drawing features, and a leakage-safe baseline trainer are implemented and tested. The next roadmap phase is dataset-backed exploratory/model validation, followed by full webcam and tapping UI integration.

## Validation Evidence

- `python -m pytest -q`: 12 passed.
- `python -c "import app; import config; import finger_tapping; import shape_drawing"`: imports successful.
- `python -m streamlit run app.py --server.headless true --server.port 8501`: started successfully at `http://localhost:8501`.
