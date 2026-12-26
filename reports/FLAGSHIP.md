# NeuroTrace release candidate

Historical build. See [final verification](FINAL_RELEASE.md) for the active package, security status and commands.

## Shared progress tracker and dependency graph

The initial audit identified reusable ROC-HCI and UCI manifests, local fold checkpoints, Phase 0 evaluation and plots, archived HUBU and CNN demos, an eight-second browser landmark pipeline, pointer summaries, optional bearer vaults, Alembic, FastAPI PDF generation, Playwright and a Vercel allowlist packager. Legacy inference/fusion is isolated. Mobile and physical devices have no validation record. The release uses a single app and a separate command-line research pipeline.

| Branch | Dependencies | State |
|---|---|---|
| A · scientific verification | manifests → predictions → audit → eligibility | Implemented and verified |
| A · capture | motion functions → quality checks → session | Implemented but requires physical verification |
| B · reliability | session → device and protocol checks → independent report | Implemented and verified for software checks |
| B · fusion | paired records + compatible targets → train → validate | Blocked by dataset availability. Simulation experimental |
| C · workbench | motion functions + authorized records → summaries → exports | Implemented and verified |
| C · operations | session → storage + retention + registry → staging → tests | Implemented and verified locally |

Shared contract uses a UUID, UTC timestamp, task kind, numeric values with units in names, synthetic flag, device class, protocol nt-motion-2 and model none. In-memory frames, pixels and raw trajectories stay out of summary exports. The optional vault and PDF support explicitly consented sampled drawing coordinates.

## Scientific verification and operational decision

**Release scope** — Movement measurements, quality feedback, comparison, research exports and offline evidence. Production remains unchanged. No model qualified for browser predictions. The [independent audit](SCIENTIFIC_VERIFICATION.md) and [computed benchmark](../results/flagship/recomputed.csv) detail the tests. The source catalog contains 30 references, nine marked core, and the Phase 0 directory has 12 figures. Review depth is documented separately.

We matched all 14 distinct runs to the ground truth and verified saved model hashes, grouped splits and first-fold predictions. All 50 SST splits reproduced. The mean ROC area of 0.99942 has a conditional interval of 0.99786–1.000. **Collection batch alone yielded 0.800 AUC** and lower sample frequency 0.8022. The additional batch has 36 PD records and no controls. A repeat on the original batch still yielded 0.99802. Sampling and pressure remain plausible shortcuts. Blinking-template AUC was 0.96814. The image and hybrid per-record AUCs were 0.90667 and 0.98444. The hand model reached MAE 0.60786 (0.56231–0.65448) on 489 hands in 241 parsed groups. These internal estimates use different endpoints and aggregation rules.

**Implemented and verified** — The [registry](../dashboard/registry.json) is built from completed run IDs after verifying local checkpoint and prediction digests. Each entry lists source hashes, split hash, preprocessing revision, estimator settings, representation, target, evaluation, size and [card](../models/research/README.md). The ready endpoint checks its digest and aggregate assets. Changing both the manifest and checksum defeats this integrity check. Review trusted releases and never deserialize third-party pickles. The release includes metadata only. The older HUBU and archive summaries on the Models screen are historical comparators.

**Blocked by dataset availability** — Current hand capture uses 21 landmarks and image-plane thumb–index distance divided by wrist-to-middle-knuckle distance over eight seconds. ROC-HCI uses angle features, distinct segmentation and timing, training-fold feature selection and scaling. The released checkpoint is a fold example. A side override cannot resolve unverified mirroring. The archived HUBU pipeline lacks demonstrated parity with the browser. Wave, line and spiral captures have no verified source-equivalent disease head. UCI pressure, timebase, tablet units and templates cannot be assumed for pointer events. SST raster training centered the bounding box on a 224-pixel white image with two-pixel black ink. A phone photo can differ in cropping, rotation, guide marks, contrast and line width. Uploaded images receive a bounded local ink check only. Hybrid inference requires both matching inputs.

## Capture, history and research tooling

**Implemented but requires physical verification** — The hand path validates lighting, one tracked hand, landmark bounds, side stability, wrist displacement, frame rate, duration, visibility and gaps. It measures opening and closing rates, amplitude and speed decrement, interval irregularity, hesitations, pauses, movement onset and a windowed spectral peak. Midpoint derivatives exclude unreliable intervals and require 80% usable values. Normalized jerk uses RMS jerk times mean interval cubed divided by mean amplitude. These engineering choices extend NT01 and NT02 in the [review](../docs/research/LITERATURE_REVIEW.md). Onset is time to cross a movement threshold, with no clinical reaction-time calibration.

Drawing uses a 500-unit canvas and separates strokes for speed and acceleration. It measures length, direction changes, interruptions, sample rate, guide deviation, coverage and stroke-level RMS error. A guided trace must approach at least 65% of 601 guide samples within 25 units. Mouse, touch and pen are distinct. Mixed inputs are rejected. Pen pressure is omitted when absent or constant at the common 0.5 default. Relative pressure remains device-specific. These checks do not certify the sensor.

**Implemented and verified** — The guided path remains Hand → Drawing → Analyze → Report. The research JSON export lists task measurements, source quality, intended target, preprocessing, limitations, null model output and null uncertainty. Raw video is processed locally. History groups by task, device class, protocol, model and real/demo mode. Comparisons estimate an early baseline from up to three earlier visits, last-three mean, sample SD and bilateral differences. With at least five earlier values and nonzero MAD, an exploratory flag identifies deviation beyond three scaled MADs. This rule has no clinical threshold. Browser device class cannot identify a specific physical instrument. Switching between devices of the same class may still confound trends.

The [workbench](../workbench/README.md) manages pseudonymous cohorts and instrument aliases, validates batch consent, rejects duplicates and stores summaries transactionally. It shares the capture extractors. It supports registration by digest, comparison, distribution summaries, longitudinal analysis, withdrawal and exports with rotated aliases and visit order. Stable retest ICC(A,1) is descriptive, requires at least five pairs and is **experimental**. No inference about significant clinical change or progression is implemented. No real longitudinal validation was performed.

## Paired data and reliability

* [Roche v2](https://doi.org/10.1038/s41598-022-15874-4) reports 316 recently diagnosed participants, touchscreen tapping and tracing. The paper and supplement describe paired task collection. Individual-level data are by request. [Seoul study](https://doi.org/10.1007/s40120-026-01023-w) includes touch, spiral and wave with PD/control labels. Its 296-person final cohort cannot be counted as verified usable pairs. Ethical and privacy restrictions require author approval. Neither provides an open authorized identity/visit table here.
* The [PPMI data guide, §15.1](https://www.ppmi-info.org/sites/default/files/docs/PPMI%20Data%20User%20Guide.pdf#page=53) lists DAS drawing and ST12 dexterity. A dexterity code does not establish a webcam tapping trace. [Qualified access and a data use agreement](https://www.ppmi-info.org/access-data-specimens/download-data) are required. No access request was sent. The [HUBU release](https://zenodo.org/records/17738775) and [ParkinsonHW](https://doi.org/10.24432/C5Q01S) lack a verified common key. See the [eligibility register](../datasets/REGISTRY.md) for other sources.
* Locally verified compatible pairs number **zero**. Missing-modality frequency and eligible participant counts in restricted sources are unknown. Require consent, compatible target, participant, visit, hand and acquisition conditions before fitting. No pooling or invented pairings. The future same-hand expert rating target is specified in the [proposal](../docs/research/RESEARCH_PROPOSAL.md).

**Experimental** — The offline [fusion simulator](../inference/research_fusion.py) encodes ordered standardized features, checks support bounds and exercises means, positive weights, concatenated feature heads, exponential quality weights and inverse-variance weighting. Tests cover disagreement, invalid measurements, uncertain scores, different visits, missing tasks and incompatible scales. It accepts only synthetic unit-scale inputs. The app never invokes it. Independent scores and reported changes cannot be treated as probabilities.

**Blocked by dataset availability** — No validated predictive uncertainty, device OOD detector or calibrated probability is available. Input checks, support ranges, cross-validation intervals and model confidence are different quantities. [Calibration research](https://proceedings.mlr.press/v70/guo17a.html) and [selective classification](https://proceedings.mlr.press/v206/pugnana23a.html) motivate evaluating held-out calibration and risk versus coverage independently before fitting any rejection policy. The Phase 0 coverage analysis dropped five of fifteen SST controls. No threshold transfers to user sessions.

**Experimental explanations** — TreeSHAP contributions sum to the hand model output to within 9 × 10⁻¹⁵. The top feature was stable in 96.3% of cases under a small seeded perturbation. Top-feature occlusion changed estimates more than bottom-feature occlusion. [Integrated gradients](../results/flagship/integrated_gradients.json) on the affine hybrid logit agreed with block occlusion to within 7 × 10⁻¹⁶ on 38 held-out examples. These contributions concern standardized embeddings and descriptors. [Grad-CAM](../results/figures/phase0/sst-cam.png) and [pressure window sensitivity](../results/figures/phase0/pressure-windows.png) remain offline diagnostics. Per-stroke deviations describe recordings. Clinical causation, raw sequence tapping attribution, learned stroke attribution and validated cross-task contributions are **not implemented**.

## Production engineering, privacy and deployment

**Implemented and verified locally** — FastAPI validates typed summaries, consent and comparison compatibility. A bundle saves one or two hands and one drawing in a single transaction. POST bodies require a declared size up to 256,000 bytes. Invalid payloads return generic errors. Request logs contain method, route template, duration and status. Bearer secrets stay in memory in the web UI and server storage uses their digests. Owners are scoped separately. Alembic revision 002 adds save time. Existing entries start a retention window at migration. The optional vault defaults to 90 days and purges on save/read or by scheduled command. Browser history expires on access with a configurable local period. SQLite secure deletion is enabled on the application connection and in the workbench. Logical deletion cannot guarantee erasure of copies, filesystem snapshots, backups, device storage or prior exports.

The user confirms sending summaries and sampled drawing coordinates for a non-demo PDF. Server persistence requires separate consent. Local profile history and exported files are sensitive. Use a private profile, TLS, a protected origin and encrypted storage. The browser downloads MediaPipe libraries and model resources from external hosts. Supply-chain review, access throttling, backup governance and independent privacy review remain necessary before public vault use.

The [browser benchmark](../results/flagship/browser-cost.json) repeated deterministic synthetic extraction 30 times. Median/p95 hand time was 0.7/1.2 ms and spiral time 7.0/10.7 ms. Outputs matched across repeats. The page reported about 11.7 MB of JS heap. This excludes real detector latency and native memory. CPU model-only p50/p95 was 65.8/199.0 µs for the hand regressor and 1.99/3.29 ms for the SST forest. The encoder plus 75 images took 3.336 s. [Detailed measurements](SCIENTIFIC_VERIFICATION.md) include process memory. No live model timing is reported because none is active.

The allowlisted Vercel package serves the browser and stateless PDF/API routes. It disables accounts and excludes checkpoints, databases and private datasets. Offline Python handles costly inference. ONNX conversion would need an eligible estimator and parity corpus. MLflow and DVC would duplicate current local run IDs, hashes and manifests at this scale. None was introduced. The CI workflow checks formatting, tests, migration, browser flows, staged package and Docker build. Production promotion is intentionally manual. Docker, remote CI execution, managed PostgreSQL and cloud staging were **not verified**. No production credentials or cloud settings were modified.

## Release verification and remaining gates

* **Implemented and verified** — 59 Python tests passed with three dependency warnings. The three Node suites passed. Ruff and Prettier checks passed on the release selection. SQLite migration to revision 002, retention command and vault readiness passed in an isolated database. The benchmark runner completed all 14 configurations. It leaves original fitted models unchanged in replay mode.
* **Implemented and verified locally** — The packaged browser-only app passed Playwright on Chrome. Checks included synthetic replay, a simulated camera with actual frame callbacks, shutdown, pointer drawing, invalid drawing, a corrupted image, review, two-page PDF, structured JSON with absent predictions, consent, local history, offline explanations and mobile-width layout. This automated test substitutes the landmark detector. A separate network-isolated test with cached MediaPipe and local HUBU videos rejected one recording at the tracking boundary and another for an interrupted signal, then advanced one to drawing. These purposively selected clips do not estimate an acceptance rate. No thresholds were relaxed.
* **Implemented but requires physical verification** — Check both hands on webcam and mirrored clips, verify selected side, count openings against video timestamps, repeat with occlusion, low light, a moving camera, dropped frames and permission denial. Test a mouse, finger touch and pressure-capable pen separately on spiral and wave, including aborted strokes and missing pressure. Repeat across devices and browser zoom levels. Confirm camera indicator stops, consent cancellation sends nothing, PDF and history preserve provenance, exports omit raw frames and deletion removes displayed records. Record OS, browser, device, frame rate and failure reason. Do not use personal recordings without consent.
* **Blocked by dataset availability** — Browser severity prediction, disease classification, validated fusion, device transfer, calibrated uncertainty and clinical change thresholds. **Blocked by compute or infrastructure** — local Docker execution and hardware verification. **Not implemented** — automatic production promotion, live model monitoring, external clinical inference and remote multi-tenant research administration.
* **Deployment status** — Read-only checks of [live health](https://neurotrace-jet.vercel.app/api/v1/health) and [availability](https://neurotrace-jet.vercel.app/api/v1/models) reported browser storage, offline metrics available, server storage off, live predictions off and fusion off. The tested candidate is a separate local artifact. The [archive](../output/NeuroTrace-candidate.zip) contains 24 allowlisted files, 156,821 bytes. Its [SHA-256](../output/NeuroTrace-candidate.sha256) is `2bde85df54a22766231d284c4f4c99528130aac6578d05d6a5c7db8f31590cea`. Both output files are intentionally ignored by Git.

## Reproduction from parkinsons_ai

Use Python 3.12 and Node 22.17. For the vault, use a private database and back it up before applying migrations. The default local path is neurotrace.db. In one shell, with the web environment active, run

```powershell
python -m pip install -r requirements-dev.txt
python -m playwright install chromium
python -m alembic upgrade head
python -m dashboard.retention
python -m uvicorn dashboard.main:app --host 127.0.0.1 --port 8041 --no-access-log
```

Use a second shell for software and release checks. The complete legacy suite also needs requirements.txt and the scientific environment. The tests below that use saved research records require the authorized local inputs. The CI subset runs without private datasets.

```powershell
node tests/motion.mjs
node tests/research.mjs
node tests/workbench.mjs
node workbench/cli.mjs compare
python -m pytest -p no:cacheprovider -q tests/test_neuro.py tests/test_release.py tests/test_research_fusion.py
python deployment/smoke.py
```

The smoke command creates a fresh app directory and prints its location. To package exactly that build after a successful test, supply the printed path to `python deployment/archive.py`. This workspace used `python deployment/archive.py scratch/candidate-i9xfdhv9/app`. The archive command rejects differences from a fresh build. For the optional real-clip check set NT_TEST_CLIP to an authorized local file and NT_VISION_CACHE to the folder of previously cached Tasks Vision assets named by SHA-256 of their URLs. Run `python tests/local_clip.py` against the loopback server. It refuses external asset requests and never exports frames.

For scientific replay use [the setup and acquisition instructions](REPRODUCE.md). The local Windows virtual environment used the additional LightGBM install in ignored scratch/mltools.

```powershell
$env:PYTHONPATH="$pwd/scratch/mltools"
$env:OMP_NUM_THREADS="1"
.venv/Scripts/python.exe -m evaluation.benchmark
.venv/Scripts/python.exe -m pytest -p no:cacheprovider -q
```

In a new environment with the pinned Phase 0 requirements, CPU Torch, torchvision, Pillow, psutil and authorized inputs installed, `python -m evaluation.benchmark --fit --figures` performs fresh grouped fits and regenerates figures and tables. Run this in a clean workspace. The default replay requires original ignored manifests, predictions and trusted checkpoints. A Git clone alone cannot reproduce those artifacts without acquisition and fitting. See the [workbench commands](../workbench/README.md) for cohort operations.

## File map for this cycle

* Web changes in dashboard/main.py, reports.py, static/{capture,motion,neuro,sessions}.mjs. New static/research.mjs, registry.json, registry.sha256 and retention.py. New migrations/versions/002_retention.py.
* New evaluation/{benchmark,flagship,flagship_splits,flagship_ig,release_registry}.py, inference/research_fusion.py and results/flagship/ aggregate outputs. Existing training sources and checkpoints reused.
* New workbench/{analysis.mjs,cli.mjs,README.md}, tests/{local_clip.py,research.mjs,workbench.mjs,test_release.py,test_science.py,test_research_fusion.py}, pytest.ini. Updated tests/browser.py and motion.mjs.
* Updated deployment/prepare.py, .github/workflows/verify.yml, .env.example and .dockerignore. New deployment/smoke.py, archive.py and .gitattributes. Updated README, engineering notes, progress log, literature review, reproduction and technical report. New [scientific verification](SCIENTIFIC_VERIFICATION.md) and this release report.
