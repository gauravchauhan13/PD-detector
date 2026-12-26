# NeuroTrace Phase 0 | Evidence for two motor tasks

[Follow-up verification and browser integration](FLAGSHIP.md) includes independent replay and a collection-batch audit.

**Research status, 25 December 2026.** Internal experiments complete for the available representations. Browser prediction, clinical classification, progression estimates and cross-task fusion remain unavailable. [Generated tables](TABLES.md) · [Reproduction](BASELINE_REPRODUCTION.md) · [Run instructions](REPRODUCE.md) · [Model cards](../models/research/README.md)

## 1. Abstract

We reconstructed two published methods using released webcam-derived hand features and tablet trajectories. Across 489 hands, fold-local selection and boosted regression produced mean absolute error (MAE) 0.608 rating units. For 75 steady-template and 70 blinking-template recordings the geometric and pressure forest yielded mean split ROC areas of 0.9994 and 0.9681. Removing pressure information affected the estimates. Joining an image embedding to movement summaries did not establish superiority to the forest. No licensed, verified paired cohort was available to test cross-task fusion.

## 2. Introduction

A browser can report task completion, tapping intervals and trace properties without inferring a condition. The engineering question is which published signals can be reconstructed and validated on data resembling those tasks. The statistical target must be defined separately for each release.

## 3. Related work

[Islam et al.](https://doi.org/10.1038/s41746-023-00905-9) estimated a hand-specific clinical item. [Chandra et al.](https://pmc.ncbi.nlm.nih.gov/articles/PMC8533717/) classified participant groups from tablet spirals. [Lipsmeier et al.](https://doi.org/10.1038/s41598-022-15874-4) collected touchscreen tapping and tracing repeatedly. [Lee et al.](https://doi.org/10.1007/s40120-026-01023-w) evaluated co-collected smartphone tasks. The latter two justify looking for paired data but do not validate webcam and pointer fusion.

## 4. Literature review

The [review](../docs/research/LITERATURE_REVIEW.md) covers 30 indexed records including nine detailed open-text extractions, eight supporting section reviews and 13 contextual references of varying depth. We added NT29–30 as methodological context after the baseline review. [Paper-level notes](../docs/research/PAPER_ANALYSIS.md) separate reported methods from interpretation. This targeted search lacks systematic dual screening. We did not inspect every supplement or verify citation counts. Bibliographic leads cannot establish effectiveness.

## 5. Research gap

NT02 shows why a zero item score does not identify a disease-free participant. NT06 highlights uncertainty under domain shift. [The evidence gaps](../docs/research/RESEARCH_GAPS.md) concern device transfer, selective rejection, repeated assessments, and incremental value when both inputs measure a compatible outcome. The present cohorts have no verified identity bridge.

## 6. Research objectives and hypotheses

The [proposal](../docs/research/RESEARCH_PROPOSAL.md) asks whether quality weighting can reduce same-hand rating MAE at 90% coverage on an unseen device family. This remains **untested**. Feasible secondary questions concern the value of timing alone, pressure, geometry and the incremental value of a rasterized image. Exploratory contrasts were specified in [extensions](EXTENSIONS.md) after the spiral baseline runs.

## 7. Dataset description

[Audit and eligibility](../datasets/REGISTRY.md) record access decisions, provenance and exclusions. NT01 has 489 usable hands in 241 parsed groups versus 250 participants reported. Only five records have rating 4. ParkinsonHW has 77 source files, 62 PD and 15 controls. We excluded one nonmonotonic trace per template and one duplicate blinking trajectory. SST retained 60 PD and 15 controls, DST 55 PD and 15 controls. These are overlapping tasks, never 145 independent people. Filenames proxy identity in the archive. No age or device adjustment was possible. HUBU had no source rating mismatches in 234 local records. Its endpoint and protocol were kept separate.

## 8. Methodology

[Acquisition](../datasets/acquire.py) verifies pinned SHA-256 values. [Audit code](../datasets/audit.py) validates inputs and writes disjoint group partitions. [Training](../training/phase0.py) checks the manifest and row order. Each tapping group was held out once. Each template used 50 stratified half splits, shared across variants. For the SST comparison we rasterized each trajectory on a centered 224-pixel canvas with a fixed stroke width. All standardization and supervised fitting took place inside training partitions. The encoder was frozen. No outer predictions determined settings.

## 9. Mathematical formulations

For the source tapping representation the thumb and index vectors from the wrist give θ = arccos((u·v)/(‖u‖‖v‖)). NT01 reports angular speed |Δθ|/Δt. Released summaries preclude rechecking landmark preprocessing. For spirals set r = √(x²+y²), θ = unwrap(atan2(y,x)), RSS = Σ(r−a−bθ)² at the least-squares fit and R² = 1−RSS/Σ(r−mean(r))². Pressure rate is the number of local maxima divided by elapsed seconds. Each logistic feature block is scaled as (x−μ)/(σ√d), using training statistics, block width d and unit scale for zero variance.

MAE = mean |y−ŷ|. Quadratic kappa uses the observed versus chance disagreement ratio with weights (i−j)²/16. Brier loss is mean (p−y)². ECE sums absolute mean score minus class fraction weighted by occupancy of ten equal bins. Classification uses p ≥ 0.5. PR area uses trapezoidal integration. Average precision is also exported.

## 10. Model architectures

The tapping baseline performs fold-local recursive elimination then LightGBM regression. The two controls retain all 53 columns or frequency and period prefixes only. NT05 motivates 100-tree forests using one or two interpretable features. NT06 and NT09 motivate testing a frozen visual representation. The [extension](../training/spatial.py) uses ImageNet EfficientNet-B0 global pooling, the two dynamic descriptors, or both blocks with the same balanced L2 logistic head. This small-data experiment trains the head only. Hybrid here describes two representations of one drawing. A temporal tapping network requires ordered frame data unavailable in the NT01 release.

## 11. Experimental setup

[Protocol](PROTOCOL.md), [configuration](../configs/phase0.json), [experiment records](../experiments/) and [evaluation](../evaluation/phase0.py) record inputs, software, CPU, seeds, losses, timings and IDs. The forest uses seed 42 plus fold number. Fixed parameters remove the need for a tuning partition. Outer validation is internal. There is no separate final test cohort. The [loss curves](../results/figures/phase0/prefix-loss.png) replay increasing numbers of trees from the saved first fold. Their endpoints were checked against saved losses. The tapping validation curve represents one held-out group. No stopping decision was made with it.

## 12. Baseline reproduction

See the [reproduction report](BASELINE_REPRODUCTION.md) for exact differences in feature elimination, interpolation, template exclusions, software and evaluation. NT01 started at the public feature table. NT05 reproduced a subset of Table 2. Neither reconstruction is an independent replication on newly recruited participants.

## 13. Experimental results

[Generated results](TABLES.md) cover 14 distinct configurations. The tapping baseline reached quadratic weighted kappa 0.535 and MAE 0.608 (95% group bootstrap 0.562–0.654). Rating-specific MAEs were 0.809, 0.400, 0.558, 0.943 and 1.586 from 0 to 4. The highest category was sparsely sampled. [Tapping confusion and residuals](../results/figures/phase0/tap-predictions.png).

For binary metrics we also averaged each person's held-out scores across splits before thresholding. SST classified all 60 PD records and 14 of 15 controls correctly, Brier 0.0132. DST classified 53 of 55 PD records and 11 of 15 controls correctly, Brier 0.0553. Per-record AUC was 1.000 for SST and 0.970 for DST. These differ from mean split AUC. [SST curves](../results/figures/phase0/sst-predictions.png) · [DST curves](../results/figures/phase0/dst-predictions.png) · [Full metrics](../results/metrics/phase0/).

## 14. Comparative analysis

The [prior HUBU cumulative logit](../dashboard/static/bench/tapping.json) recorded 0.521 MAE. The [archived EfficientNet](../dashboard/static/bench/drawing.json) recorded 0.625 accuracy and 0.722 AUC on images with inferred groups. Different targets, people, image sources and evaluation splits rule out ranking them against Phase 0. On the matched SST folds the logistic trajectory, raster and hybrid heads produced per-record AUCs 0.964, 0.907 and 0.984. Their Brier scores were 0.083, 0.133 and 0.063. The more expensive hybrid fell short of the prespecified two-feature forest. No model was promoted.

## 15. Ablation studies

[Paired differences](../results/benchmarks/phase0/paired.csv) use the same resampled groups across variants. Timing alone raised MAE by 0.126 (0.081–0.173). All 53 features changed it by −0.007 (−0.021 to 0.007). The data do not demonstrate a gain from elimination. Dropping pressure and refitting the residual-only forest reduced AUC by 0.059 SST and 0.042 DST. Hybrid minus raster was +0.078 (−0.010 to +0.189), hybrid minus trajectory +0.020 (0.000 to 0.070). Neither interval excludes zero. These exploratory intervals are unadjusted for multiple comparisons.

[Hand ablations](../results/figures/phase0/tap-ablations.png) · [Steady template](../results/figures/phase0/sst-ablations.png) · [Blinking template](../results/figures/phase0/dst-ablations.png)

## 16. Explainability analysis

[Hand features](../results/figures/phase0/tap-features.png) show speed interquartile range and amplitude decrement prominent in normalized split counts. Forest impurity importance and feature distributions are available for [SST](../results/figures/phase0/sst-features.png) and [DST](../results/figures/phase0/dst-features.png). Correlated features can exchange importance. [Grad-CAM](../results/figures/phase0/sst-cam.png) averages positive, individually normalized final convolution maps for the first held-out raster fold. Gradients follow the fitted positive logit through scaling and pooling. This coarse aggregate cannot localize a clinical sign.

[Temporal pressure sensitivity](../results/figures/phase0/pressure-windows.png) subtracts peaks contributed by one time decile while holding duration and geometry fixed, then recomputes first-fold forest scores. This post-hoc perturbation measures reliance on counts across time. The forest itself has no sequence memory. No temporal hand attribution can be recovered from unordered summaries.

## 17. Robustness and uncertainty analysis

Masking pressure with training medians lowered per-record AUC to 0.899 SST and 0.949 DST. Masking amplitude increased tapping MAE to 0.693. These are artificial stress tests. The bootstrap resampled 1,000 sets of groups for tapping and resampled within class for drawing. Intervals condition on existing predictions and exclude retraining and device variability. Perfect SST ranking yields a degenerate [1,1] interval. This reveals a limitation of resampling a small perfectly separated sample.

Retaining the 68 SST scores farthest from 0.5 eliminated the one error but retained only ten controls. At 63 retained DST records, four errors remained. Distance from 0.5 can change who is assessed. No safe abstention cutoff was established. Median prediction times were about 98 µs per hand and 53 µs per SST record for the primary fitted estimators, excluding capture and preprocessing. The image head additionally requires a 21.4 MB encoder. Hardware and concurrent fits affect timings.

## 18. Limitations

The papers guided feature selection on these public cohorts. Prior preprocessing may use cohort-wide information. Identity mapping, pressure units, signal processing and upstream tracking remain imperfectly verified. Repeated splits share training examples. Fifteen controls constrain specificity estimates. Device, site, age and medication effects, wave transfer, validity over time, raw tapping sequences and clinical generalization remain unresolved. Fusion, device transfer and temporal network superiority cannot be concluded.

## 19. Ethical and privacy considerations

Public accessibility does not imply consent for reidentification. Exclude filenames, comments, identities and demographics from model predictors. Keep individual predictions, manifests and weights local. Respect agreements before acquiring restricted sources. Consent, withdrawal procedures, independent review, privacy controls and subgroup analysis are prerequisites for a new clinical collection. The browser distinguishes invalid captures, descriptive results and unavailable prediction. No patient score is inferred from the research models.

## 20. Conclusion

The offline workflows are executable, with two documented failed attempts and one identical repeat. Timing alone lost information. Adding an image branch did not establish a reliable advantage over simpler drawing features. No tested result validates the proposed two-task predictor.

## 21. Future work and gates

1. **Literature** — targeted review documented, depth identified per source.
2. **Datasets** — cleared for the two internal reconstructions only. Participant linkage and external data remain unresolved.
3. **Baselines** — two partial methodological reproductions completed.
4. **Development** — controlled feature and image extensions completed. Temporal webcam modelling deferred.
5. **Evaluation** — internal comparisons completed. Independent evaluation pending.
6. **Fusion** — unvalidated and disabled. Require consented same-person, hand and visit linkage, a common endpoint, quality measures and missing-input controls before fitting.
7. **Deployment** — prediction release withheld. Require independent device/site evaluation, calibration and coverage checks, preprocessing parity and a release checkpoint. Existing browser measurement functionality remains separate.

The next scientific study should collect webcam and pointer tasks at the same visit, document device family and treatment state, obtain blinded same-hand ratings and reserve entire sites and device families before any tuning. Compare simple and quality-aware combinations at fixed coverage. Stable-state repeats are required before studying longitudinal change.

## 22. Verified references

[Reference register with access depth](../docs/research/RESEARCH_COMPARISON.csv) · [BibTeX](../docs/research/REFERENCES.bib) · [Nine core study notes](../docs/research/PAPER_ANALYSIS.md) · [Dataset sources and licenses](../datasets/REGISTRY.md). NT01 and NT05 are the numerical reproduction sources. Other references support the rationale or identify future directions only.
