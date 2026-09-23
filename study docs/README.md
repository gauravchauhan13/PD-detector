# Parkinson's Motor Assessment Platform

Research and educational prototype for objective finger-tapping measurements and UCI spiral drawing analysis.

> This application is a research and educational prototype. It does not diagnose Parkinson's disease and does not replace evaluation by a qualified healthcare professional.

## Current implementation

- Reusable UCI Spiral parser with participant and diagnosis labels.
- Drawing trajectory features for duration, path length, coordinate range, velocity, acceleration, pauses, pressure, and grip angle.
- Timestamp-aware tapping distance measurement, smoothing, tap detection, derivatives, decrement, rhythm, and hesitation features.
- Lazy OpenCV and MediaPipe adapters so the package remains importable without a camera or optional MediaPipe installation.
- Focused synthetic tests for parser and measurement behavior.
- Anonymous filesystem session storage for raw signals and extracted features.
- Full raw landmark capture, MediaPipe Tasks skeleton overlays, quality gating, and guided left/right tapping recording.

The notebook remains preserved as exploratory provenance. New code uses repository-relative paths from `config.py`.

## Run

```powershell
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe -m pytest -q
.venv\Scripts\python.exe -m streamlit run app.py
```

The first MediaPipe Tasks startup downloads `models/hand_landmarker.task` from the official MediaPipe model storage if it is not already present.

The UCI dataset is not bundled. Place raw files beneath `data/raw/uci_spiral/` and keep control and Parkinson files in separate directories when loading them programmatically. NewHandPD is not processed automatically unless its format is verified.

Physical webcam validation and MediaPipe tracking require local hardware and an installed compatible MediaPipe build.

## Detailed Documentation

- [Complete project overview](PROJECT_OVERVIEW.md)
- [Finger-tapping study guide](FINGER_TAPPING_STUDY_GUIDE.md)
- [Running guide](RUNNING_GUIDE.md)
