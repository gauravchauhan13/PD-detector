# Running Guide

## 1. What This Project Runs

The project is a local Streamlit research prototype with:

- Finger tapping from a browser webcam.
- MediaPipe hand landmarks.
- Left/right independent assessment storage.
- UCI drawing trajectory analysis.
- Optional drawing model loading.
- Session CSV, JSON, and PDF exports.

It is not a diagnostic tool.

## 2. Requirements

Recommended environment:

- Windows, Linux, or macOS.
- Python 3.12.
- A browser with camera permission support.
- A working webcam for live tapping.
- Network access on first MediaPipe Tasks setup so the hand model can be downloaded.

The repository already contains a `.venv` environment on the development machine. On a new machine, create one first.

## 3. Create or Select the Environment

From the project folder:

```powershell
cd "E:\SEM 4\PD detector"
python -m venv .venv
.venv\Scripts\Activate.ps1
```

If PowerShell blocks activation, run Python through the environment directly instead:

```powershell
.venv\Scripts\python.exe --version
```

You can also select `.venv\Scripts\python.exe` as the VS Code Python interpreter.

## 4. Install Dependencies

```powershell
.venv\Scripts\python.exe -m pip install --upgrade pip
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Important packages include:

- `streamlit`
- `streamlit-webrtc`
- `opencv-python`
- `mediapipe`
- `numpy`
- `pandas`
- `scipy`
- `plotly`
- `pytest`
- `reportlab`

The current MediaPipe Tasks package may not expose the old `mp.solutions` API. The project supports the current Tasks API and downloads this model automatically when needed:

```text
models/hand_landmarker.task
```

## 5. Run the Test Suite First

```powershell
.venv\Scripts\python.exe -m pytest -q
```

A successful current run reports:

```text
22 passed
```

If tests fail, do not begin webcam debugging until the failure is understood.

## 6. Start the Application

Use a free port. Port 8505 is the documented development port:

```powershell
.venv\Scripts\python.exe -m streamlit run app.py --server.headless true --server.port 8505
```

Open:

```text
http://localhost:8505
```

To stop the server, focus the terminal running Streamlit and press `Ctrl+C`.

If the port is already in use, choose another one:

```powershell
.venv\Scripts\python.exe -m streamlit run app.py --server.headless true --server.port 8506
```

## 7. Stop Stale Streamlit Processes on Windows

Only use this when you are sure the listed processes belong to this project:

```powershell
Get-CimInstance Win32_Process |
    Where-Object { $_.CommandLine -match 'streamlit.*app.py' } |
    Select-Object ProcessId,CommandLine
```

Stop the listed project processes:

```powershell
$processes = Get-CimInstance Win32_Process |
    Where-Object { $_.CommandLine -match 'streamlit.*app.py' }
$processes | ForEach-Object { Stop-Process -Id $_.ProcessId -Force }
```

Then start one clean process using the `.venv` interpreter.

## 8. Open Finger Tapping

1. Open the application.
2. Choose **Finger Tapping** in the navigation panel.
3. Check the disclaimer.
4. Select `Left` or `Right`.
5. Leave **Camera handedness** on `Corrected for this camera` for the current selfie-camera setup.
6. Allow browser camera permission when prompted.
7. Select the camera device if the WebRTC control offers a device selector.

The live status should identify the detected hand. Do not begin the test until the displayed hand matches the selected hand.

## 9. Record the Left Hand

1. Select `Left`.
2. Keep the entire left hand visible.
3. Hold the hand approximately stable.
4. Wait for the readiness state.
5. During the countdown, prepare the hand.
6. Tap the index finger against the thumb repeatedly.
7. Use clear opening and closing motion.
8. Continue until the 10-second recording completes.
9. Choose **Analyze webcam recording**.
10. Review the quality category and graphs.

The left assessment is saved only after analysis passes the quality gate.

## 10. Record the Right Hand

1. Select `Right`.
2. Repeat the same procedure.
3. Check that the displayed detected hand says `Right`.
4. Complete the countdown and tapping period.
5. Analyze the recording.

The right assessment is saved separately from the left assessment.

## 11. Saved Left/Right Files

For one session, files are stored under:

```text
data/sessions/<session_id>/
    metadata.json
    left_tapping_raw.csv
    left_tapping_features.json
    right_tapping_raw.csv
    right_tapping_features.json
```

A left recording never overwrites the right recording. The Results page displays whether each side is saved.

## 12. Results Page

Open **Results** to see:

- Stored artifacts.
- Left/right comparison table.
- JSON download buttons.
- Research PDF report download.

The comparison is descriptive only. The application does not calculate a combined diagnosis or a 50/50 score.

## 13. Offline CSV Fallback

When browser WebRTC is unavailable, use the offline uploader. A minimum tapping CSV must contain:

```text
timestamp,normalized_distance
```

A richer CSV can also contain:

```text
frame_number
index_x,index_y,index_z
thumb_x,thumb_y,thumb_z
wrist_x,wrist_y,wrist_z
middle_mcp_x,middle_mcp_y,middle_mcp_z
raw_distance
frame_width,frame_height
handedness
```

The richer schema enables index-tip velocity and acceleration features.

## 14. Camera Position and Lighting

For reliable tracking:

- Keep the hand inside the frame.
- Show the palm and fingertips clearly.
- Avoid strong backlighting.
- Use even front lighting.
- Keep the background reasonably uncluttered.
- Keep the hand at a comfortable distance.
- Avoid covering the thumb or index fingertip.
- Do not move the whole arm excessively.
- Close other applications using the webcam.

The two sample camera images indicate a normal selfie-camera orientation. Use the corrected camera mode first.

## 15. Understanding the Status Messages

### `WAITING FOR SELECTED HAND`

The selected hand has not been detected reliably.

### `COUNTDOWN`

The selected hand is visible and the readiness countdown is running.

### `RECORDING`

The 10-second signal is being recorded.

### `RECORDING COMPLETE`

The recording window has ended. Analyze it or start a new recording.

### `Wrong hand detected`

MediaPipe sees a hand, but its corrected label does not match the selected hand. Check the camera-handedness setting and physically switch hands if necessary.

### `Insufficient tracking quality`

The recording did not contain enough reliable frames, motion, valid taps, or continuity. Repeat the test rather than interpreting the output.

## 16. Why Quality Can Be Poor

The quality gate considers:

- Valid tracked frames.
- Expected frame count.
- Missing frames.
- Effective FPS.
- Signal continuity.
- Signal range and variance.
- Valid tap count.

A test can be Poor even when the camera works if:

- The hand is visible but not moving enough.
- Thumb/index movement is too small.
- Too few cycles are completed.
- The camera stream is slow.
- The hand leaves the frame.
- The wrong hand is selected.
- Browser frames are dropped.

The result panel shows diagnostic values to help identify the reason.

## 17. Shape Drawing Workflow

1. Navigate to **Shape Drawing**.
2. Upload a trajectory CSV containing at least `x`, `y`, and `timestamp`.
3. Review extracted duration, path length, coordinate ranges, velocity, acceleration, pauses, pressure, and grip statistics.
4. Expand **Dataset characteristics** to inspect row count, participants, tests, diagnosis counts, missing values, and timestamp intervals.
5. Optionally upload a compatible serialized drawing model.
6. Treat any model output as experimental.

## 18. Complete Assessment Workflow

The **Complete Assessment** page supports:

1. Left tapping CSV.
2. Right tapping CSV.
3. Shape drawing CSV.
4. Independent analysis and storage.

No unsupported combined score is calculated.

## 19. Data and Privacy

The prototype uses anonymous session IDs. It does not require personal identifiers. Camera frames are processed for motor measurements and are not automatically uploaded as a video recording by this repository.

Review the local `data/sessions/` directory before sharing the project because it can contain raw movement data.

## 20. Troubleshooting

### The app says `streamlit-webrtc` is unavailable

Use the workspace interpreter explicitly:

```powershell
.venv\Scripts\python.exe -m streamlit run app.py --server.headless true --server.port 8505
```

Check the package:

```powershell
.venv\Scripts\python.exe -m pip show streamlit-webrtc
```

### MediaPipe has no `solutions` attribute

This is expected for newer MediaPipe builds. The project uses the Tasks API and the `hand_landmarker.task` asset.

### Camera permission was denied

Allow camera access for the browser and reload the page. Check operating-system privacy settings as well.

### The camera selector shows the wrong device

Choose another device in the WebRTC control, close applications using other cameras, and reload the page.

### The app is showing an old UI

Stop stale Streamlit processes, start one `.venv` process, and hard-refresh the browser.

### Port conflict

Use a different port, for example 8506.

### Test output differs from expected

Run the test suite through the same interpreter used to launch Streamlit:

```powershell
.venv\Scripts\python.exe -m pytest -q
```

## 21. What Has Not Been Clinically Validated

The following remain research limitations:

- No clinical diagnosis.
- No official MDS-UPDRS scoring.
- No validated tapping severity labels.
- No claim that amplitude alone indicates impairment.
- No claim that left/right asymmetry indicates disease.
- No clinical accuracy, sensitivity, specificity, or F1 claim for tapping.
- Physical webcam testing depends on local hardware and environment.

## 22. Recommended Run Checklist

```text
[ ] Select the .venv Python interpreter
[ ] Install requirements.txt
[ ] Run pytest
[ ] Start one Streamlit process
[ ] Open localhost URL
[ ] Allow camera permission
[ ] Select Left
[ ] Verify Detected hand: Left
[ ] Record and analyze Left
[ ] Confirm left_tapping_features.json exists
[ ] Select Right
[ ] Verify Detected hand: Right
[ ] Record and analyze Right
[ ] Confirm right_tapping_features.json exists
[ ] Open Results
[ ] Review left/right comparison
[ ] Download JSON/CSV/PDF artifacts
```
