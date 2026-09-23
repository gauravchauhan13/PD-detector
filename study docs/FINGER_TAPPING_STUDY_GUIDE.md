# Finger-Tapping Motor Assessment Study Guide

## 1. Purpose and Scope

This document explains the finger-tapping module in the Parkinson's Motor Assessment Platform in enough detail for a student, researcher, or developer to study, reproduce, test, and extend it.

The module measures objective movement characteristics from repeated thumb-index tapping captured by a webcam. It is a research and educational prototype. It is not a diagnostic system, does not assign an official MDS-UPDRS score, and must not be used as a substitute for assessment by a qualified healthcare professional.

The system separates four ideas:

1. **Measurement**: what the camera and hand tracker observe.
2. **Signal processing**: how observations are cleaned and transformed.
3. **Feature extraction**: how a recording is summarized numerically.
4. **Optional modeling**: how a separately trained research model could consume features.

No clinical conclusion is embedded in the camera, signal-processing, or feature-extraction code.

## 2. End-to-End Pipeline

```text
Browser Webcam
      |
      v
streamlit-webrtc / OpenCV frame representation
      |
      v
MediaPipe Hand Landmarker
      |
      v
21 hand landmarks + handedness
      |
      v
Selected hand validation
      |
      v
Thumb-index distance and wrist-middle-MCP hand reference
      |
      v
Normalized, timestamped signal
      |
      v
Quality checks
      |
      v
Signal filtering
      |
      v
Tap minima detection
      |
      v
Amplitude, velocity, acceleration, rhythm, hesitation features
      |
      v
Quality gate
      |
      v
Plots, raw CSV, feature JSON, session report
      |
      v
Optional experimental ML model
```

The timer does not begin when the browser first opens the camera. It begins only after the selected hand is detected and the readiness countdown completes. This prevents time spent positioning the hand from being treated as test data.

## 3. Important Source Files

### `finger_tapping/hand_tracker.py`

Owns MediaPipe initialization and frame-level landmark extraction. It supports both the older MediaPipe Solutions API and the newer MediaPipe Tasks API. With current MediaPipe versions, it uses the official `hand_landmarker.task` model stored under `models/`.

Responsibilities:

- Initialize MediaPipe.
- Load or download the official hand-landmarker model.
- Process BGR OpenCV frames.
- Extract all 21 landmarks.
- Return the important landmarks in `LandmarkFrame`.
- Draw the hand skeleton on the live frame.
- Preserve handedness information.

### `finger_tapping/measurement.py`

Owns typed landmark data and geometric measurements.

Responsibilities:

- Represent a timestamped landmark frame.
- Calculate raw thumb-index distance.
- Calculate hand-size-normalized distance.
- Flatten a landmark frame into a reproducible raw-data row.

### `finger_tapping/webrtc.py`

Owns browser-camera frame processing.

Responsibilities:

- Receive frames from `streamlit-webrtc`.
- Use `time.perf_counter()` for monotonic timing.
- Wait for the selected hand.
- Display the readiness countdown.
- Record only the configured test duration.
- Save valid rows in a thread-safe buffer.
- Draw thumb/index markers and the connecting line.
- Report status, FPS, detected hand, and frame counts.

### `finger_tapping/filters.py`

Provides selectable signal filters:

- Moving average.
- Savitzky-Golay.
- Butterworth low-pass.

### `finger_tapping/signal_processing.py`

Provides smoothing and timestamp-aware numerical derivatives.

### `finger_tapping/tap_detector.py`

Detects local minima in the normalized distance signal using `scipy.signal.find_peaks`. Minima correspond approximately to thumb-index closing/contact events.

### `finger_tapping/feature_extractor.py`

Calculates session-level features from timestamps, normalized distance, optional index-tip coordinates, and detected taps.

### `finger_tapping/quality.py`

Calculates tracking percentage, missing frames, effective FPS, continuity, signal range, signal variance, and Good/Acceptable/Poor quality.

### `app.py`

Provides Streamlit navigation, camera controls, plots, saved assessment status, downloads, and the research disclaimer.

## 4. Landmark Model

MediaPipe provides 21 landmarks per detected hand. The module uses these important points:

| Index | Landmark | Use |
|---:|---|---|
| 0 | Wrist | Hand-size reference |
| 4 | Thumb tip | Thumb-index distance |
| 5 | Index MCP | Important structural landmark |
| 8 | Index tip | Thumb-index distance and index trajectory |
| 9 | Middle MCP | Hand-size reference |

A `LandmarkFrame` contains:

```python
LandmarkFrame(
    timestamp,
    frame_number,
    handedness,
    thumb_tip,
    index_tip,
    wrist,
    index_mcp,
    middle_mcp,
    landmarks,
)
```

Each point is represented as `(x, y, z)` in MediaPipe normalized/image-relative coordinates. These are not centimeters.

## 5. Handedness and Camera Orientation

MediaPipe's handedness convention depends on whether the input is mirrored. A selfie camera can show a visually mirrored image while the frame passed to the tracker is unmirrored. If the convention is not handled, a user's left hand can be labeled as right.

The current app defaults to the corrected orientation used for the project camera. The Finger Tapping page also exposes a camera-handedness option:

- **Corrected for this camera**: recommended for the current camera setup.
- **Use raw MediaPipe labels**: useful for testing another camera pipeline.

Always verify the live label before recording. The app displays the detected hand and warns when it does not match the selected hand.

## 6. Raw Distance Measurement

Let the thumb tip be $T=(T_x,T_y,T_z)$ and the index tip be $I=(I_x,I_y,I_z)$.

The 3D landmark-space distance is:

$$
D_{raw} = \sqrt{(I_x-T_x)^2+(I_y-T_y)^2+(I_z-T_z)^2}
$$

A 2D alternative is:

$$
D_{2D} = \sqrt{(I_x-T_x)^2+(I_y-T_y)^2}
$$

The default implementation retains the landmark-space distance and does not label it as a physical distance.

## 7. Hand-Size Normalization

A hand closer to the camera appears larger. To reduce that effect, the raw thumb-index distance is divided by a hand reference distance.

Let $W$ be the wrist and $M$ be the middle MCP landmark:

$$
R_{hand}=\sqrt{(M_x-W_x)^2+(M_y-W_y)^2+(M_z-W_z)^2}
$$

The normalized signal is:

$$
D_{normalized}=\frac{D_{raw}}{R_{hand}}
$$

The implementation rejects a non-positive hand reference. It also rejects invalid, infinite, or missing values rather than silently manufacturing a measurement.

## 8. Raw Recording Schema

A successful live row contains approximately:

| Field | Meaning |
|---|---|
| `timestamp` | Seconds from the beginning of the recording |
| `frame_number` | Camera frame sequence number |
| `frame_width` | Width of the source frame |
| `frame_height` | Height of the source frame |
| `handedness` | Corrected detected hand label |
| `thumb_x/y/z` | Thumb-tip coordinates |
| `index_x/y/z` | Index-tip coordinates |
| `wrist_x/y/z` | Wrist coordinates |
| `middle_mcp_x/y/z` | Middle-MCP coordinates |
| `raw_distance` | Unnormalized landmark-space distance |
| `normalized_distance` | Primary tapping signal |
| `tracking_valid` | Whether the row passed landmark validation |

After analysis, the saved signal also receives:

- `filtered_distance`
- `index_velocity`
- `index_acceleration`

Raw and derived columns are kept together in the saved CSV so the analysis can be reproduced.

## 9. Timing and FPS

The module does not assume 30 FPS. Every frame uses a monotonic high-resolution clock. For a signal with timestamps $t_0, t_1, ..., t_n$:

$$
\Delta t_i=t_i-t_{i-1}
$$

Effective FPS is estimated as:

$$
FPS_{effective}=\frac{N-1}{t_{last}-t_{first}}
$$

The test duration is limited to the configured value, currently 10 seconds by default. Frames received after the limit are ignored. This prevents an open browser tab from inflating missing-frame counts.

## 10. Readiness Countdown

The recording state is:

```text
WAITING FOR SELECTED HAND
        |
        v
COUNTDOWN: READY 3, READY 2, READY 1
        |
        v
RECORDING
        |
        v
RECORDING COMPLETE
```

The selected hand must be visible continuously enough for the countdown to proceed. If it disappears before recording begins, the readiness timer resets.

## 11. Signal Filtering

The raw distance is retained. Tap detection uses a filtered copy.

### Moving average

For a window of $k$ samples:

$$
\hat{x}_n=\frac{1}{k}\sum_{j=0}^{k-1}x_{n-j}
$$

Advantages:

- Simple.
- Stable.
- Easy to inspect.

Disadvantages:

- Can smooth sharp contacts.
- Can introduce edge effects.

### Savitzky-Golay

Fits a local polynomial across a window. It often preserves peak shape better than a moving average but requires an odd window and enough samples.

### Butterworth low-pass

Suppresses high-frequency noise using a frequency cutoff. The cutoff must be below the Nyquist frequency:

$$
f_c < \frac{f_s}{2}
$$

The current UI uses a moving-average default for predictable behavior. The filtering module supports additional methods for research comparison.

## 12. Tap Detection

A tap is represented by an opening, closing/contact minimum, and reopening. Since the distance is small during contact, closing events appear as local minima.

The detector:

1. Validates equal-length timestamps and signal arrays.
2. Requires strictly increasing timestamps.
3. Searches for minima by applying `find_peaks` to the negative signal.
4. Applies a minimum time interval between accepted events.
5. Keeps the lower minimum if two candidates occur too close together.
6. Estimates cycle amplitude from surrounding opening values.

The minimum interval prevents multiple detections from one noisy closing event.

The detector deliberately excludes incomplete edge cycles when a full local cycle cannot be established.

## 13. Per-Tap Amplitude

For a detected closing minimum at index $c$, the surrounding signal is used to estimate the open value. The cycle amplitude is approximately:

$$
A_{tap}=D_{open}-D_{close}
$$

The feature vector stores:

- `tap_amplitudes`
- `tap_times`
- `tap_count`
- mean, median, minimum, maximum amplitude
- amplitude standard deviation
- amplitude coefficient of variation

The coefficient of variation is:

$$
CV_A=\frac{\sigma_A}{\mu_A}
$$

When the mean amplitude is zero, the implementation returns a safe zero rather than dividing by zero.

## 14. Frequency and Rhythm

For recording duration $T$ and valid tap count $N$:

$$
frequency=\frac{N}{T}
$$

If tap times are $T_1,T_2,...,T_N$, inter-tap intervals are:

$$
ITI_i=T_i-T_{i-1}
$$

The module reports:

- Mean ITI.
- Median ITI.
- ITI standard deviation.
- ITI coefficient of variation.

$$
CV_{ITI}=\frac{\sigma_{ITI}}{\mu_{ITI}}
$$

## 15. Hesitation Detection

A long interval is evaluated relative to the person's own rhythm rather than using only a universal number. The current implementation uses:

$$
threshold=median(ITI)\times hesitation\_multiplier
$$

A default multiplier of 2.0 is configurable. The output includes:

- `hesitation_count`
- `longest_pause`
- `hesitation_timestamps`

A missing-hand interval is a tracking problem, not automatically a motor hesitation. Quality metrics should be considered alongside hesitation features.

## 16. Velocity

For normalized scalar distance $D(t)$:

$$
v_D(t)=\frac{dD(t)}{dt}
$$

The implementation uses actual timestamps through numerical derivatives.

When index-tip coordinates are available, the module also calculates vector index velocity. For each coordinate:

$$
v_x=\frac{x_n-x_{n-1}}{t_n-t_{n-1}},\quad
v_y=\frac{y_n-y_{n-1}}{t_n-t_{n-1}},\quad
v_z=\frac{z_n-z_{n-1}}{t_n-t_{n-1}}
$$

The vector magnitude is:

$$
|v|=\sqrt{v_x^2+v_y^2+v_z^2}
$$

Reported velocity statistics include mean, median, peak, and standard deviation.

## 17. Acceleration

Acceleration is calculated from velocity:

$$
a(t)=\frac{dv(t)}{dt}
$$

Acceleration is especially sensitive to noise because it differentiates a derivative. The implementation filters the distance signal before feature extraction and reports:

- Mean acceleration.
- Peak acceleration.
- RMS acceleration.
- Acceleration standard deviation.

RMS acceleration is:

$$
a_{RMS}=\sqrt{\frac{1}{N}\sum_{i=1}^{N}a_i^2}
$$

Large isolated values should be treated as a possible tracking artifact, not automatically as a meaningful motor observation.

## 18. Amplitude Decrement and Trend

For a sequence of tap amplitudes, the first and last portions are compared:

$$
Decrement(\%)=
\frac{A_{early}-A_{late}}{A_{early}}\times100
$$

A linear regression of amplitude against tap number gives a slope:

- Negative slope: amplitudes decrease across the sequence.
- Near-zero slope: amplitudes are relatively stable.
- Positive slope: amplitudes increase across the sequence.

These are objective experimental measurements. They are not diagnostic scores.

## 19. Tracking Quality

The quality object includes:

- Valid frames.
- Expected frames.
- Missing frames.
- Effective FPS.
- Detection percentage.
- Continuity percentage.
- Valid taps.
- Signal range.
- Signal variance.
- Quality category.
- Usability gate.

A recording is rejected when it lacks sufficient frames, continuity, movement, or valid taps. The UI displays:

```text
Insufficient tracking quality. Please repeat the test.
```

This prevents obviously unusable recordings from being presented as meaningful assessments.

## 20. Feature Vector

A valid saved feature vector can include:

```python
{
    "hand": "Left" or "Right",
    "test_duration": float,
    "tap_count": int,
    "tap_frequency": float,
    "mean_amplitude": float,
    "median_amplitude": float,
    "minimum_amplitude": float,
    "maximum_amplitude": float,
    "amplitude_std": float,
    "amplitude_cv": float,
    "amplitude_decrement_percent": float,
    "amplitude_slope": float,
    "mean_velocity": float,
    "median_velocity": float,
    "peak_velocity": float,
    "velocity_std": float,
    "mean_acceleration": float,
    "peak_acceleration": float,
    "rms_acceleration": float,
    "acceleration_std": float,
    "mean_iti": float,
    "median_iti": float,
    "iti_std": float,
    "iti_cv": float,
    "hesitation_count": int,
    "longest_pause": float,
    "tracking_percentage": float,
    "effective_fps": float,
    "tracking_quality": "GOOD" or "ACCEPTABLE",
    "tap_amplitudes": list[float],
    "tap_times": list[float],
}
```

Poor recordings are not treated as valid feature vectors for interpretation.

## 21. Left and Right Assessments

Left and right tests use independent processor keys and storage files. Within one session:

```text
sessions/<session_id>/
    left_tapping_raw.csv
    left_tapping_features.json
    right_tapping_raw.csv
    right_tapping_features.json
```

The Results page presents a comparison table with separate rows. It does not average the results or convert asymmetry into a diagnosis.

## 22. Visualizations

The tapping result page provides:

1. Raw and filtered normalized distance versus time.
2. Detected tap markers.
3. Tap amplitude versus tap number.
4. Linear amplitude trend.
5. Velocity versus time.
6. Acceleration versus time.
7. Inter-tap interval versus interval number.

Visual inspection is important. A researcher should check whether detected minima correspond to actual visible tapping cycles.

## 23. Session Storage

The session store creates an anonymous UUID-like session ID. It stores:

- `metadata.json`
- hand-specific raw CSV files
- hand-specific feature JSON files
- drawing features when available
- generated PDF report

No name, phone number, address, or government identifier is required.

## 24. Optional Machine Learning

A tapping model must not be trained without appropriate tapping labels. The current system prepares feature vectors but does not claim a tapping severity model.

A future model would need:

- Properly labeled recordings.
- Participant-aware splitting.
- A documented target.
- Reproducible preprocessing.
- Held-out evaluation.
- No leakage between recordings from the same participant.

The drawing model and tapping model are separate concepts. Their outputs must not be averaged without aligned participant-level ground truth.

## 25. Synthetic Testing Strategy

The test suite includes synthetic behavior for:

- Periodic tapping.
- Decreasing amplitude.
- Irregular timestamp derivatives.
- Invalid timestamps.
- Tracking quality failure.
- Parser and session persistence.

Recommended future tests include:

- Long-pause hesitation.
- Missing frame sections.
- No-motion signal.
- Very small amplitude.
- Multiple hands.
- Wrong hand.
- MediaPipe blank-frame processing.
- Full browser recording flow.

## 26. Common Failure Modes

### Wrong hand detected

Check the camera-handedness selector. Use the corrected mode for the current selfie camera. Confirm the displayed detected-hand label before recording.

### Poor quality with very large missing frames

Ensure the app is current and restart the Streamlit process. The recorder ignores frames after the 10-second test window. Check the displayed valid frames, FPS, continuity, signal range, and valid tap count.

### Few or zero taps

Keep the hand fully visible, increase lighting, move farther from the camera if fingertips are cropped, and tap with clear opening and closing motion.

### FPS is low

Close other camera-using applications, reduce browser load, improve lighting, and use a smaller camera resolution if supported.

### MediaPipe cannot initialize

Use the workspace virtual environment. The current Tasks API requires `models/hand_landmarker.task`; the app downloads it automatically if network access is available.

## 27. Research and Safety Boundaries

This module measures movement characteristics. It does not:

- Diagnose Parkinson's disease.
- Produce official MDS-UPDRS scores.
- Convert normalized distance into centimeters.
- Treat an amplitude threshold as a clinical severity rule.
- Assume greater or smaller amplitude alone determines impairment.
- Claim clinical validity without clinician-labeled validation data.

The required disclaimer is displayed in the application:

> This application is a research and educational prototype. It does not diagnose Parkinson's disease and does not replace evaluation by a qualified healthcare professional.
