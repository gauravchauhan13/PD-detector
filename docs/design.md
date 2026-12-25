> **Historical prototype document.** For current NeuroTrace commands, model evidence and limitations, see the [project overview](../README.md). Earlier risk tiers and cross-task weighting are retired.

# User Experience & Interface Design Specification
## AI-Based Parkinson's Disease Motor Screening System (`parkinsons_ai`)

**Document Version:** 1.0.0  
**Status:** Living Design Specification  
**Design Philosophy:** Clinically Clear, Minimalist Cognitive Load, High-Contrast Real-Time Feedback

---

## 1. Visual Design Principles & Tokens

The application interface is engineered to accommodate participants and operators who may be experiencing tremors, motor impairment, visual fatigue, or cognitive strain:

- **High-Affordance Controls:** Large touch/click targets ($\ge 44 \times 44\text{ px}$) with distinctive active, hover, and disabled states.
- **Immediate Sensory Feedback:** Real-time visual calipers and mirrored camera views to provide intuitive motor alignment without requiring verbal explanation.
- **Defensive Error Messaging:** Clear diagnostic states preventing confusing dead-ends (e.g., distinguishing "model not trained" from "detection error").

### 1.1 Color Tokens & Theming
The design utilizes semantic CSS Custom Properties with automatic dark mode support:

```css
:root {
  --bg: #f6f8fb;          /* Soft slate neutral background */
  --card: #ffffff;        /* Pure white elevated container */
  --tx: #1b2430;          /* High-contrast charcoal text */
  --mut: #667085;         /* Low-emphasis caption text */
  --ac: #2563eb;          /* Primary medical action blue (Cobalt) */
  --bd: #e4e8ee;          /* Crisp card boundary borders */
  --warn: #b45309;        /* Warm amber diagnostic alert */
  --success: #16a34a;     /* Forest green touch/completion state */
  --danger: #ef4444;      /* High-visibility caliper line & error red */
}

@media (prefers-color-scheme: dark) {
  :root {
    --bg: #10151c;
    --card: #182029;
    --tx: #e6ebf2;
    --mut: #93a1b3;
    --ac: #6ea0ff;
    --bd: #27323f;
    --warn: #fbbf24;
    --success: #22c55e;
    --danger: #ef4444;
  }
}
```

---

## 2. Current Implemented Screen Layouts

The single-page screening dashboard is organized into vertical analytical cards:

```text
+-----------------------------------------------------------------------------------------+
| [Header] Parkinson's AI Screening  (research / educational use only) [v6 - Live dist]   |
+-----------------------------------------------------------------------------------------+
| [Session Card]                                                                          |
|   Patient/Session ID: [ S-mvgd12a        ]   Status: Tapping ML: trained · Drawing: ...|
+-----------------------------------------------------------------------------------------+
| [Card 1: Finger Tapping]                                                                |
|   Mode: [ One hand (auto) v ]   Target taps: [ 10 ]                                     |
|   [ Camera preview ] [ Start test ] [ Stop (disabled) ]                                 |
|   Target 0 = unlimited taps; press Stop.                                                |
|                                                                                         |
|   +-----------------------------+   +-------------------------------------------------+ |
|   |                             |   | Big Status: [ PREVIEW / START TAPPING ]         | |
|   |   VIDEO STREAM (Mirrored)   |   |                                                 | |
|   |                             |   | +---------------------------------------------+ | |
|   |   (●) Thumb Tip             |   | | THUMB–INDEX DISTANCE         [ Real-time ]  | | |
|   |    |                        |   | |                                             | | |
|   |    | [ 4.8 cm ] Badge       |   | | 4.8 cm                                      | | |
|   |    |                        |   | | RIGHT hand: 4.8 cm gap (3D tip: 6.0 cm)     | | |
|   |   (●) Index Tip             |   | +---------------------------------------------+ | |
|   |                             |   |                                                 | |
|   |   Canvas Caliper Overlay    |   | Live taps — Left: 0  Right: 4  Tracking: right  | |
|   +-----------------------------+   +-------------------------------------------------+ |
|                                                                                         |
|   [Results Grid after test: Taps Detected, Duration, Rate, Amplitude, Decrement, Score] |
|   [Kinematic Waveform Canvases: Amplitude % | Inter-tap intervals (s) | Signal & Peaks] |
+-----------------------------------------------------------------------------------------+
| [Card 2: Drawing Analysis]                                                              |
|   Drawing Type: [ Spiral v ]                  Input Mode: [ Draw on Screen ] [ Upload ]  |
|   "Draw the shape shown on the left as accurately as possible."                         |
|   +---------------------------+   +---------------------------+                         |
|   | EXAMPLE — COPY THIS SHAPE |   | YOUR DRAWING              |                         |
|   | (Vector SVG Template)     |   | (Interactive HTML5 Canvas)|                         |
|   +---------------------------+   +---------------------------+                         |
|                                   |  [ ↶ Undo ]  [ ✕ Clear ]  |                         |
|                                   |  [ Analyze Drawing ]      |                         |
|   [Results Section:]                                                                    |
|   +---------------------------+   +---------------------------+                         |
|   | User Drawing Preview      |   | Grad-CAM Attention Heatmap|                         |
|   +---------------------------+   +---------------------------+                         |
|   [Results Grid: PD-pattern likelihood %, AI Drawing Motor Score (0-4)]                 |
|   [Dynamic Disclaimer: Trajectory recorded for future temporal dynamics analysis]       |
+-----------------------------------------------------------------------------------------+
| [Card 3: Combined Assessment]                                                           |
|   [ Compute final result ]                                                              |
|   [Grid: Finger Tapping % | Drawing % | Combined Screening Risk %]                      |
|   Big Result: AI Screening Result: Low-Risk Pattern                                     |
+-----------------------------------------------------------------------------------------+
| [Footer] Non-diagnostic legal disclaimer                                                |
+-----------------------------------------------------------------------------------------+
```

---

## 3. Real-Time Canvas Caliper Specification

### 3.1 Visual Elements & Rendering Mechanics
Because both the `<video>` element and `<canvas>` overlay are mirrored using CSS `transform: scaleX(-1)`, all 2D canvas drawing coordinates are transformed:
1. **Skeleton Joints:** Rendered in sky-blue (`#38bdf8`) for the Left hand and lime-green (`#4ade80`) for the Right hand, with 3 px connecting lines and 4 px joint dots.
2. **Measurement Line:** 4 px solid bright red line (`#ef4444`) connecting Landmark 4 and Landmark 8.
3. **Caliper Anchors:** Concentric rings at Landmark 4 and Landmark 8 consisting of a 7 px filled red circle surrounded by a 2 px crisp white stroke (`#ffffff`).
4. **Centered Caliper Badge:**
   - Position: Computed midpoint: $mx = (x_4 + x_8) / 2$, $my = (y_4 + y_8) / 2$.
   - Mirror Compensation: Rendered inside a `ctx.save()` block with `ctx.translate(mx, my)` and `ctx.scale(-1, 1)` so the badge text is read left-to-right by the viewer.
   - Pill Container: Dark slate background (`rgba(15, 23, 42, 0.90)`), 6 px border-radius, bordered in green (`#22c55e`) when touching ($\le 0.15\text{ cm}$) and red (`#ef4444`) when open.
   - Text: Bold 15 px sans-serif in white (`#ffffff`). When pinched, displays `0.0 cm (Touch)`; otherwise displays `${gap.toFixed(1)} cm`.

---

## 4. Planned UI Specification: Modality C (Facial Expression)

To preserve the established ergonomic design, the future Facial Expression assessment will be added as Card 3 (re-numbering Combined Assessment to Card 4):

```text
+-----------------------------------------------------------------------------------------+
| [Card 3: Facial Expression Assessment]                                                  |
|                                                                                         |
|   Protocol: [ Neutral Resting Face (3s) v ]    [ Camera Preview ]  [ Record Task ]      |
|                                                                                         |
|   +-----------------------------+   +-------------------------------------------------+ |
|   |                             |   | Stage: [ RESTING FACE: LOOK DIRECTLY AT CAMERA ]| |
|   |   FACIAL PREVIEW (Mirrored) |   | Timer: [ 00:03 ]                                | |
|   |                             |   |                                                 | |
|   |       /-------------\       |   | +---------------------------------------------+ | |
|   |      /   O       O   \      |   | | FACIAL MOBILITY INDEX        [ Tracking ]   | | |
|   |     |        |        |     |   | |                                             | | |
|   |     |       ---       |     |   | | Dynamic Range: Normal (0.82)                | | |
|   |      \               /      |   | | Blink Rate: 16 blinks/min                   | | |
|   |       \-------------/       |   | | Hemifacial Symmetry: 94%                    | | |
|   |   (Head Alignment Oval)     |   | +---------------------------------------------+ | |
|   +-----------------------------+   +-------------------------------------------------+ |
|                                                                                         |
|   [Results Grid: Hypomimia Probability %, Blink Interval (s), Masked Facies Score (0-4)]|
+-----------------------------------------------------------------------------------------+
```

### 4.1 Facial Assessment States & Operator Flow
1. **Camera Permission & Framing State:**
   - Displays a dashed semi-transparent guide oval on the video feed.
   - Guides the participant until their face is centered and frontal ($|\text{yaw}| < 10^\circ, |\text{pitch}| < 10^\circ$).
2. **Task Protocol Selection:**
   - *Task 1: Neutral Masking (3s):* Participant looks straight ahead without speaking or smiling; checks for involuntary micro-movements and resting rigidity.
   - *Task 2: Dynamic Mobility (3s):* Participant performs a maximal smile followed by brow raise; measures speed of onset and amplitude.
   - *Task 3: Spontaneous Blinking (10s):* Natural resting count of blink frequency and duration.
3. **Safety & Privacy Indicator:**
   - Prominently displays: `"Local Browser Processing — No Video Transmitted to Server"`.

---

## 5. Multimodal Results Presentation Specification

The Final Assessment Card will unify the tri-modal outputs:

```text
+-----------------------------------------------------------------------------------------+
| [Card 4: Combined Multimodal Assessment]                                                |
|                                                                                         |
|   [ Compute Final Integrated Assessment ]                                               |
|                                                                                         |
|   +------------------+  +------------------+  +------------------+  +-----------------+ |
|   | Finger Tapping   |  | Shape Drawing    |  | Facial Expression|  | Combined Risk  | |
|   | 14% Risk         |  | 78% Risk         |  | 42% Risk         |  | 48% Risk        | |
|   | (Left Hand)      |  | (Spiral)         |  | (Hypomimia Index)|  | [Indeterminate] | |
|   +------------------+  +------------------+  +------------------+  +-----------------+ |
|                                                                                         |
|   +-----------------------------------------------------------------------------------+ |
|   | MOTOR PATTERN ASSESSMENT: INDETERMINATE SCREENING PATTERN                         | |
|   | Elevated irregularity detected in drawing test, but tapping motor rhythm remains  | |
|   | within normative bounds. Facial expressivity demonstrates mild asymmetry.         | |
|   +-----------------------------------------------------------------------------------+ |
|                                                                                         |
|   [!] DISCLAIMER: Academic screening pattern only. Not a medical UPDRS assessment.     | |
+-----------------------------------------------------------------------------------------+
```

### 5.1 Missing Modality Visual Handling
If an operator executes only 1 or 2 tests:
- Completed modalities show solid border with respective probability and feature breakdowns.
- Incomplete modalities display a muted container: `"Not Performed in this Session"`.
- The Combined Result displays: `"Partial Assessment (Tapping + Drawing only; confidence reduced by missing facial modality)"`.

---

## 6. Defensive Error States & Visual Notifications

| Error Condition | Trigger | UI Presentation | Operator Action |
| :--- | :--- | :--- | :--- |
| **Model Not Trained** | Backend `.pt` or `.joblib` file missing | Amber warning pill: `"Model not trained; showing rule-based score only"` | Informative; no broken UI or crash |
| **No Hand Detected** | Participant hand outside video frame | Canvas status: `"No hand detected — keep hand fully visible in good light"` | Reposition hand in view |
| **Too Few Taps** | Operator presses Stop with $< 3$ taps recorded | Warning alert below video: `"Target not reached / too few taps: repeat test"` | Re-run tapping test |
| **Camera Permission Denied** | User blocks browser webcam access | Red modal dialog: `"Webcam permission required for motor tracking"` | Grant browser camera access |
| **Corrupted Drawing** | Uploaded file is non-image or unreadable | Form alert: `"Unreadable image file. Please upload a clear PNG/JPG drawing"` | Upload valid image |
| **ROI Width/Height Zero** | Video stream stalls or is empty | Frame skipped silently with `EMPTY` landmark fallback | Automatic recovery; no crash |
