# Capture compatibility and physical verification

**Hardware status — requires physical verification.** The tests below use synthetic signals in memory. No participant data, browser-labelled reference set, or live hardware was used for this check.

## Automated evidence

Run from the project root with Node 22 and the Python test environment.

```powershell
node tests/motion.mjs
node tests/compatibility.mjs
python -m pytest -q tests/browser_compat.py
```

The [compatibility test](../tests/compatibility.mjs) passed 48 combinations of width, height, hand, apparent palm size and frame rate. Eight drawing cases passed. Fourteen registered models were excluded from browser prediction. [The backend parity test](../tests/browser_compat.py) passed 14 fixture round trips and rejected four incompatible changes per fixture. The project pytest.ini also includes this file.

* **Hand.** Projections use 640×480, 1280×720, 1920×1080 and 480×640, left and right, palm lengths 16% and 32% of frame height, and 15, 30 and 60 fps. The synthetic 2 Hz input must produce 16 openings in eight seconds, within 0.04 Hz by cycle interval. Pixel-space thumb–index distance divided by palm length must be invariant to those projections. The tests check timestamp ordering, duration, frequency, movement, missing tracks and repeatability. They cannot verify a camera clock or detector on real hands.
* **Drawing.** Mouse, touch, varying stylus pressure and a constant 0.5 stylus fallback are simulated on spiral and wave. Logical 500-unit coordinates must survive 240, 500 and 800 CSS-pixel canvases. Renderer calls use a 10-unit guide and four-unit stroke. The synthetic path exactly follows a three-turn radius-200 spiral or three-cycle wave. Equal paths sampled at 30, 60 and 120 Hz retain their length, with speed scaling by elapsed time. Only the varying pen example yields pressure. An observed constant other than 0.5 can still be a device default. Never assume physical force.
* **Integration boundaries.** Node calls real input handlers with simulated events and a canvas spy. The separate Playwright browser suite uses a generated camera stream and mock landmarks. The opt-in [recorded clip test](../tests/local_clip.py) uses a local recording, real browser decoding and cached detector assets. Reaching drawing with a clip tests execution only. Neither method verifies a physical device.

## Training compatibility decision

ROC-HCI supplies ordered angle-derived summaries. The browser uses median-filtered palm-normalized distance, an eight-second window and a reversal threshold. Different thumb and index positions can have the same distance but different wrist angles. A scaler cannot recover those angles. The released table does not support frame-by-frame detector parity. UCI tablet coordinates, time bases, pressure peaks and steady or blinking instructions differ from browser pointer events. The trajectory-only logistic input is a radial regression residual sum and pressure peak rate. A mean pen pressure is insufficient. The image branches expect a centered 224-pixel white raster with black two-pixel ink, with the hybrid additionally requiring the tablet summaries. Browser ink includes a guide on screen. A wave is a different task. [Training code](../training/spatial.py) and [model cards](../models/research/README.md) define the source representations.

Keep live models disabled. For transfer, collect authorized, independently rated browser recordings with the same task, hand and visit, plus a synchronized reference subset. Compare paired feature bias and repeatability first. Fit any mapping or retrain only inside participant-disjoint training folds. Reserve people and entire device families for evaluation. Test unsupported inputs and calibration separately. No domain adaptation or clinical performance claim follows from these software checks.

## Manual acceptance procedure

Use a local test build, a consenting authorized operator, disposable browser profile and no saved media. Close unrelated camera clients. Record the build, OS, browser version, actual camera settings, pointer type, viewport, orientation, run number, observed response and pass/fail. Never log faces, raw landmarks, access keys or medical details. Mark unavailable configurations **untested**. Repeat each supported normal case twice. All applicable checks must pass in both runs. These are engineering checks.

| Step | Action | Pass condition |
|---|---|---|
| 1 | Open Hand. Deny camera permission once, then allow and retry. | Recovery is possible, with no saved measurement on denial. |
| 2 | Test two available resolutions, ideally 640×480 and 1280×720. Inspect actual width, height and frame rate via the video track's getSettings in developer tools. | Actual resolution is logged. If both requests negotiate one mode, record one tested mode only. Overlay aligns with visible fingers. |
| 3 | With diffuse light and a supported elbow, tap at two openings per second for eight seconds after countdown. Test each hand at two distances. Confirm detected side and repeat with a manual side selection if mirrored. | Correct side appears, camera stops, measured duration 7.5–8.25 s, visible frames ≥85%, rate ≥14.95 fps and maximum gap ≤250 ms. Compare count to independent observation, flag any difference over one for review. |
| 4 | Move far enough that the palm is under 15% of frame height. Then cover the lens, overexpose it, show two hands or hide fingertips. | Each invalid condition prevents starting or triggers corrective guidance. Restore a full centered hand to recover. |
| 5 | During capture obscure the hand for one second, abruptly shift the camera, then separately interrupt the stream. Use CPU throttling for a frame-loss trial. | No completion for a tracked gap over 250 ms, measured wrist jump over 0.65 palm lengths or stopped stream. Verify actual loss before counting a throttling trial. Slow camera movement may evade detection. |
| 6 | Complete Hand. Draw the spiral from center outward and the wave left to right with mouse, touch and stylus separately. Repeat on narrow and wide viewports. Lift once in each trace. | Ink follows the pointer, no line bridges the lift, coverage ≥65%, interruptions reflect the lift and review opens. Device type matches the actual pointer. No pressure appears for mouse or touch. A supported pen may show a unitless pressure measurement. |
| 7 | Draw one short segment, switch device within a trace, clear and retry. Attempt review without a hand and with a missing drawing. Try an invalid image or clip. | Invalid or missing input requires correction. No fabricated measurements or combined prediction. A fresh valid attempt succeeds. |
| 8 | Review a valid pair without consenting to storage. Inspect network requests, exit and reload. | Separate measurements, inconclusive interpretation, no clinical score or combined probability. No raw media posted and no retained history from the trial. PDF export is a separate action that sends summaries and drawing coordinates. |

Report a failure with reproduction steps and nonidentifying observations. Recheck the affected matrix after a fix. Passing these steps does not establish diagnostic accuracy.
