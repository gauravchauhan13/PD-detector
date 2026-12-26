# NeuroTrace
**AI-Powered Motor Assessment & Research Platform**

Measure finger opening rhythm, replay hand landmarks and inspect drawing trajectories in a browser. Compare sessions against a personal baseline and explore the evidence behind offline motor models.

**[Open NeuroTrace](https://neurotrace-jet.vercel.app/) · [Read the paper](research/NeuroTrace-IEEE-Paper.pdf) · [Project overview](https://gaurav-portfolio-vert-eight.vercel.app/work/motor)**

Gaurav Chauhan, UPES · IEEE-format research draft for review. Across 27 configurations, shuffled auxiliary labels matched or exceeded the shared model in 20 of 39 tapping runs and 39 of 39 spiral runs. Disease-specific transfer remains unproven. The browser reports measurements only.

[One-page summary](research/NeuroTrace-Research-Summary.pdf) · [Supplement](research/NeuroTrace-Supplementary.pdf) · [Novelty audit](research/PRIOR_ART_AND_NOVELTY.md) · [Source and aggregate results](research/README.md)

**Release review** — Use the standalone source snapshot for technical evaluation. Its explicit file list is in `deployment/public-files.txt`. Run `python deployment/research_release.py` to rebuild the snapshot. The web archive is generated separately with `python deployment/archive.py scratch/candidate-<id>/app` after staging. Neither archive includes trained checkpoints or participant records. Physical input validation is pending. The web lock has an open Pillow advisory ([GHSA-rr9w-vmjp-9cg9](https://github.com/advisories/GHSA-rr9w-vmjp-9cg9)). The vector report path does not evaluate ImageMath expressions. Recheck before deployment.

**Previous hardened candidate** · [Final report](reports/FINAL_RELEASE.md) · [Acquisition controls](reports/CONFOUNDING.md) · [Physical checklist](reports/HARDWARE.md) · [Rights and attribution](NOTICE.md)

**Earlier candidate** · [Flagship release and verification](reports/FLAGSHIP.md) · [Scientific audit](reports/SCIENTIFIC_VERIFICATION.md) · [Research workbench](workbench/README.md)

The candidate adds quality checks, device-aware comparisons, optional history expiry, a research JSON export and a verified offline registry. To test the packaged app locally, install the development dependencies and Chromium, then run `python deployment/smoke.py`.

[Phase 0 research report](reports/TECHNICAL_REPORT.md) · [Measured results](reports/TABLES.md) · [Reproduce the experiments](reports/REPRODUCE.md)

The research models are offline. The browser reports movement measurements only. No combined prediction or clinical diagnosis is available.

![NeuroTrace landing page with a simulated hand and distance trace](docs/media/landing.png)

[Open NeuroTrace](https://neurotrace-jet.vercel.app/) · [Try the interactive demo](https://neurotrace-jet.vercel.app/#demo) · [Sample research PDF](docs/media/demo.pdf) · [Experiment protocol](docs/EXPERIMENTS.md) · [Engineering guide](docs/README.md)

**Research and education only.** No clinical validation, diagnostic prediction, progression assessment or combined disease risk. Demo measurements are synthetic. Published model metrics come from separate offline experiments.

The hosted version keeps saved sessions in your browser. Server accounts are disabled. PDF generation sends selected measurements and drawing coordinates to the report service with your confirmation.

## Run locally

Use Python 3.12 from this directory. Activate an isolated environment before installation. The web demo needs no model weights, training data, credentials or camera.

```sh
python -m pip install -r requirements-release.txt
python -m alembic upgrade head
python -m uvicorn dashboard.main:app --host 127.0.0.1 --port 8041 --no-access-log
```

Open [NeuroTrace](http://127.0.0.1:8041/) and select **Try Interactive Demo**. For live recording use localhost or HTTPS and allow jsDelivr and Google model downloads. Chrome was used for verification.

### Guided assessment

![Browser capture of the four steps](docs/media/tour.gif)

1. **Hand** • Enable the camera or choose a local video. Check the hand label and record eight seconds of tapping. Successful capture opens the drawing step automatically.
2. **Drawing** • Trace the spiral or choose a different guide. Optionally record the other hand before drawing.
3. **Analyze** • Select **Review both tasks**. Check the trace and drawing, redo either if necessary, then select **Analyze & view report**.
4. **Report** • Review both measurements, inspect replays and download one PDF. Saving creates a separate history entry for each task.

The demo follows the same steps with synthetic recordings. History, comparison, model experiments, methodology and privacy controls are available from **Menu**.

| Timestamped hand replay | Drawing deviation and speed |
|---|---|
| ![Hand](docs/media/tapping.png) | ![Drawing](docs/media/drawing.png) |

## System design

```mermaid
flowchart LR
  C[Camera or local video] --> M[Browser MediaPipe]
  M --> Q[Timing and visibility gates]
  Q --> T[Normalized tapping]
  P[Pointer events] --> D[Stroke analysis]
  I[Image file] --> S[Local pixel inspection]
  T --> B[In-memory session]
  D --> B
  B --> R[Replay and measurements]
  B -->|Consent| L[Local history]
  B -->|Consent and access key| A[FastAPI v1]
  A --> DB[SQLAlchemy and Alembic]
  DB --> SQL[SQLite or PostgreSQL]
  B -->|Explicit report request| PDF[FastAPI and ReportLab]
  L --> E[Compare / CSV / JSON]
  A --> E
```

The browser uses native ES modules, Canvas, Pointer Events and video frame timestamps. No raw video leaves the live workflow. The server serves aggregate experiment metadata and handles optional accounts and reports. Sessions are private to the active browser profile or server access key. [Privacy, deployment and API details](docs/README.md) include known limitations.

- **Tapping** uses wrist-to-middle-knuckle normalization, peak reversals, inter-opening intervals, velocity, amplitude decrement, pauses and bilateral comparison. Distance is an image-plane estimate in palm units. A failed quality gate returns retry guidance.
- **Drawing** supports spiral, line, wave and freehand. It records position, time, interruptions and pen pressure when available. A static PNG or JPEG has no stroke history. The image preview computes dark-pixel coverage only.
- **History** supports date windows, notes, explicit saving, comparison, JSON and CSV export, and deletion. A PDF can compare the current task with a previous session of the same kind. It excludes notes and camera frames.

## Offline ML pipeline

```mermaid
flowchart TD
  H[HUBU tapping features] --> G[Split by subject ID]
  G --> F[Training-only grouped grid search]
  G --> O[Rule and ordinal model]
  F --> V[Validation calibration]
  V --> X[Held-out motor-item metrics]
  O --> X
  D[Drawing archive] --> I[Split by inferred group]
  I --> P[Pixel baseline and transfer learning]
  P --> A[Validation checkpoint selection]
  A --> Y[Held-out image metrics]
  X --> U[Hash checks and public aggregates]
  Y --> U
  U --> B[Research dashboard]
```

### Tapping results

234 recordings, 118 recorded subject IDs. Training, calibration and test sets contain 71, 23 and 24 IDs. The binary target is a **motor item above zero**. Neither a zero score nor a positive score determines diagnosis. This also applies to PD4T, which was not used here.

| Model | Accuracy on 48 recordings | Sensitivity | Specificity | F1 | ROC AUC |
|---|---:|---:|---:|---:|---:|
| Logistic regression | 87.5% | .947 | .600 | .923 | .895 |
| Random forest | 91.7% | .974 | .700 | .949 | .904 |
| XGBoost | 87.5% | .947 | .600 | .923 | .926 |
| Timing-only ablation | 79.2% | 1.000 | .000 | .884 | .692 |

The forest made three false positives and one false negative. Its 95% subject-bootstrap accuracy interval was 81.25–100%. The timing ablation predicted every test recording positive. On the ordinal task the stored rule produced MAE 1.875 and quadratic weighted kappa .059. The cumulative logistic estimator produced MAE .521 and kappa .586.

### Drawing results

204 images across 28 **inferred** groups. The test set has 24 images in four groups. This exploratory comparison mixes waves and spirals. Identity provenance is unresolved. The three pretrained networks ran eight epochs each.

| Model | Accuracy | Sensitivity | Specificity | F1 | ROC AUC |
|---|---:|---:|---:|---:|---:|
| 12 × 12 pixels + logistic regression | 41.7% | .667 | .167 | .533 | .569 |
| Pixel forest | 50.0% | 1.000 | .000 | .667 | .573 |
| Pixel XGBoost | 50.0% | 1.000 | .000 | .667 | .507 |
| ResNet18 | 58.3% | .417 | .750 | .500 | .632 |
| MobileNetV3 Small | 50.0% | .000 | 1.000 | .000 | .465 |
| EfficientNet-B0 | 62.5% | .500 | .750 | .571 | .722 |

EfficientNet missed six of twelve positive images. Its grouped accuracy interval spans 41.7–83.3%. No image classifier is released for user uploads or canvas strokes. The tabular model inputs also differ from the browser protocol. No paired validation supports fusion.

[Motor metrics](dashboard/static/bench/tapping.json) and [image metrics](dashboard/static/bench/drawing.json) include confusion matrices, calibration errors measured by Brier score, PR area and hashes. See [data acquisition, attribution and reproduction](docs/EXPERIMENTS.md) for HUBU-FIS, the drawing archive and PD4T.

### Explaining model behavior

![Original synthetic spiral, model crop and activation overlay](docs/media/gradcam.png)

TreeSHAP contributions reconstruct the XGBoost margin before calibration. The archived EfficientNet Grad-CAM example highlights the outer end of a procedural spiral. A salient edge could reflect preprocessing or composition. Attribution does not establish medical causation.

## Docker and API

Create a local .env containing POSTGRES_PASSWORD set to a unique URL-safe value.

```sh
docker compose up --build
```

Compose binds to [localhost:8000](http://localhost:8000). The standalone Python server above exposes [OpenAPI docs](http://127.0.0.1:8041/docs), [health](http://127.0.0.1:8041/api/v1/health) and [model readiness](http://127.0.0.1:8041/api/v1/models). Run the local Python path for the verified setup. Docker execution was not verified for this candidate. PostgreSQL execution remains unverified.

## Verification and roadmap

73 Python tests passed in the full local workspace. The public snapshot contains a focused subset. Node tests exercise known-frequency signals, jitter, noise, gaps and invalid strokes. Playwright exercises the synthetic tour, reports, drawing, local history, mobile layouts and a simulated video stream with a substituted detector. See [verification details](docs/PROGRESS.md).

Next steps include verifying participant identity across drawing tasks, prospective device testing, independent evaluation of the browser protocol and deployment review. The research scope is limited to finger tapping and drawing.
