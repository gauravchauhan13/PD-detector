# NeuroTrace evidence review

See the [release investigation](../../reports/FLAGSHIP.md#paired-data-and-reliability) for the targeted follow-up on pairing and abstention.

## Scope and traceability

This is a targeted technical review, not a registered systematic review. Search date 25 December 2026 (workspace date). Search families combined Parkinson, bradykinesia or MDS-UPDRS with webcam, MediaPipe, decrement, spiral, wave, handwriting, fingertip, multimodal, longitudinal, uncertainty and source dataset names. Searches covered PubMed/PMC, Europe PMC full-text XML, publisher pages and proceedings. Crossref supplied additional bibliographic metadata. No independent citation counts, exhaustive database coverage, direct subscription access or PRISMA exclusions are claimed.

[Comparison CSV](RESEARCH_COMPARISON.csv) resolves every NT key to its title, authors, year, venue, DOI where verified, official URL and access level. [Core analysis](PAPER_ANALYSIS.md) contains study-specific evidence and audits. [BibTeX](REFERENCES.bib) is provided for reuse. Nine open journal papers received detailed section-level review, including methods, equations, results and limitations. For NT01, NT03, NT04 and NT05 we also inspected the research supplements (especially NT01 Tables 4–5, NT03 definitions, NT04 task definitions and NT05 spline/feature details). No assertion that every appendix, video or reporting checklist was read. NT10–17 provide supporting context from open text. NT18–25 are indexed or metadata-level leads, NT26–28 proceedings references. These do not support reconstruction of unstated protocols. No preprint used as a clinical baseline. The separate progression article PMC11260436 could not be retrieved through the full-text service and is excluded.

## Clinical endpoint before algorithm

NT18 identifies the clinical instrument. NT01 predicts a hand-specific expert rating. NT02 actually includes people diagnosed with PD despite a zero hand score. A patient label, an individual item, a global score and change over time require separate outcomes. The NT01 cohort was enriched for intermediate scores (108/181/141/54/5 across 0–4). Severe-end precision cannot be inferred from average error. NT11 reports far fewer monitoring studies than diagnostic studies (Results). NT10 includes 15 progression studies. These motivate collecting repeat visits rather than declaring change from two traces [NT01–03, NT10–11].

## RGB tapping

NT01 provides a reproducible feature-table starting point and compares boosted trees to shallow networks. NT02 uses projected distance, a different scale correction and a different label. Keep angle and palm-relative distance in separate pipelines. Estimate opening cadence as the reciprocal of the mean peak interval, rhythm as SD(interval)/mean(interval), and speed from time differences. These are proposed browser summaries, not a reimplementation of a clinical scale. Compare first-to-last thirds only with sufficient cycles. Signed side difference and its magnitude should use the same visit and device. With a missing hand neither is zero. NT01 supplement Table 5 distinguishes detection confidence from prediction error. Its main text reports large errors even on high-quality clips. Landmark confidence therefore cannot be substituted for calibrated uncertainty.

Frequency-domain analysis is a secondary proposal. Estimate the dominant frequency only within a contiguous, uniformly resampled window and report window duration and frequency resolution 1/T. Do not interpolate over a long absence or reuse the 10 Hz filter of NT02 below a 20 Hz sampling rate. No reviewed evidence establishes a preferred temporal network for the NeuroTrace protocol. Aggregate feature tables cannot be reshaped into valid time series.

## Static and dynamic drawing

NT05's static test means a stationary template on a digitizer. Its samples retain pressure and timing. NT09's static images do not. NT12 retained 120 citations on digitized spiral testing. NT06 found large shifts between acquisition sites even on a spiral task. NT07 and NT08 demonstrate why a trajectory can contain information missing from a scan. NT13 examines speed and pressure. NT16 considers spatial and frequency branches, a distinct question from pairing tasks. NT19–21 are leads for PaHaW, HandPD and NewHandPD, with source-specific details in the dataset register.

| Signal | Mouse | Touch | Stylus | Image |
|---|---|---|---|---|
| Coordinates, time and lift events | Pointer events | Pointer events | Pointer events | No |
| Normalized geometry | Yes | Yes | Yes | Only after separating guide from ink |
| Pressure | Exclude | Exclude unless verified | Require measured varying channel | No |
| Hover, orientation and physical force | Unverified | Unverified | Device-specific | No |

Browser contact events cannot reconstruct in-air motion. Resample and differentiate only within strokes. Report a guide coverage measure separately from nearest-path distance. A partial circle can have low nearest-path error. Treat wave and spiral as separate tasks. For a hybrid test, rasterize the exact same trajectory for the image arm so subject, class, task and recording are held fixed [design informed by NT05–09].

## Fusion, explanation and monitoring

NT03 measures both tasks in one cohort. NT04 compares single-task and concatenated feature models. Its strongest reported subset includes information outside the two permitted tasks. Neither verifies a gate combining a browser webcam trace and pointer drawing. NT23 and NT28 are transferable taxonomy and attention references, not PD trials.

Early fusion concatenates summaries. Intermediate fusion combines embeddings. Late fusion combines predictions for one shared endpoint. Cross-attention would require an explicit token design because the tasks are sequential, with no natural frame alignment. A gate could learn weights using recording quality from training-only out-of-fold predictions. Missingness may encode disability or device access, so compare against a mask-only control and report coverage by subgroup. A failed task can lead to a separate validated single-task estimate or abstention. Treat a missing modality as absent, never impute a disease label.

NT24–27 motivate a distinction between calibration, uncertainty and attribution. Assess reliability curves and risk versus retained fraction separately. Tree contributions describe the fitted margin. A Grad-CAM region warrants a guide/background occlusion test. Neither identifies pathology. NT03 demonstrates why high repeatability can coexist with weak clinical correlation. A longitudinal evaluation needs stable-state repeats, blinded change anchors, device transitions and time-forward validation. Existing history charts do not satisfy these requirements.

## Additional transfer references after the baseline review

NT29 (EMNLP proceedings abstract) assigns input-dependent weights to representations of concepts. NT30 (indexed CVPR excerpt, direct PDF retrieval failed) examines incomplete inputs and includes failures relative to a single modality. These two additional references motivate a gate ablation and a missing-input stress test only. Neither estimates benefit in a clinical cohort. No fitted model in this study uses either algorithm.
