# Independent recomputation of the Phase 0 experiments

**Decision.** All 14 archived configurations passed numerical replay. None qualified for live prediction. The new audit uses the original source data, so successful replay establishes computational consistency only. External validity, patient identity and compatibility with webcam and browser inputs remain open.

## Evidence checked

[Recomputed outputs](../results/flagship/recomputed.csv) match the registered per-record metrics, primary confidence interval endpoints and mean drawing split metrics. Each prediction file and first-fold checkpoint matched its stored hash. We checked the original source hashes, training code hashes, group manifests and configurations. We verified every saved prediction row against its fold, group and source label. Every fold covered its complete sample exactly once across training and evaluation, without a shared parsed group. Replaying every first-fold checkpoint reproduced the corresponding saved values within numerical tolerance, including the regenerated frozen image embeddings. These checks assume trusted local manifests. We could not replay later checkpoints because the original study retained only fold zero.

Tapping MAE was 0.60786 across hands, with a group-resampled 95% interval of 0.56231–0.65448 and quadratic weighted kappa of 0.53457. Steady and blinking template forest mean test-split AUCs were 0.99942 and 0.96814. The matched image-only and hybrid logistic heads reached per-record AUCs of 0.90667 and 0.98444 after averaging each record’s held-out scores. These two aggregation rules answer different questions. The full [source-specific benchmark](TABLES.md) includes all 14 comparisons and model sizes.

## Why the steady-template result warrants caution

The [audit output](../results/flagship/audit.json) includes 150 forest refits. All used the published experiment’s two descriptors, fixed 100-tree settings and 50 stratified half splits per condition. The original seed reproduced every saved prediction. Changing the split and estimator seed to 734 yielded mean AUC 0.99921. Both conditions use the same people.

* The 75 eligible traces include 36 from the additional archive batch, all labeled PD. The original batch includes 24 PD and all 15 controls. **Batch membership alone yields AUC 0.800.** Ranking by lower mean sample frequency alone gives 0.8022, computed as one minus the ascending-frequency area. This association could reflect acquisition differences or the movement itself. Neither variable was explicitly fitted as a predictor, but pressure extrema and interpolated geometry could indirectly encode collection conditions.
* Restricting the repeat to the original batch yielded 0.99802 mean AUC over 39 people. Removing the extra batch did not erase separation. A held-out batch with both classes was unavailable. The source has no verifiable multi-device holdout. Only 15 controls constrain specificity.
* Reducing pressure peak rate by 10% at test time changed forest scores by 0.044 on average in absolute value on the original splits. Masking pressure with training medians gave per-record AUC 0.899. These perturbations cannot simulate a missing physical transducer.
* [Repeated split intervals](../results/flagship/split_intervals.json) give 0.99786–1.000 for the mean split AUC. The stratified bootstrap assigns each participant one multiplicity shared across all its test appearances. We discarded two of 1,000 replicates because at least one fold lost a class. The resulting interval conditions on fitted scores and cannot measure training-set variability, cohort shift or independent clinical performance. The separate per-record AUC was 1.000 with a degenerate interval.

## Leakage, reproducibility and limitations

The tapping parser yields 241 groups for 250 reported enrollees. Consistent demographics cannot settle identity. The source audit rejects duplicate full feature rows, and the trajectory pipeline removes exact duplicate coordinates and nonmonotonic times within tasks. We found zero duplicate normalized raster byte arrays within either retained template. Variants use the same splits and one deterministic raster per trace without augmentation. Distinct raster bytes cannot exclude near duplicates or multiple records for an unidentified participant. The two drawing templates overlap in source identities and were evaluated separately.

Code review verified fold-specific scaling and supervised tapping feature elimination, and the replay checked first-fold scaler means against training rows. The original released tapping table was already correlation screened, and published hyperparameters and drawing feature choices reflect these same cohorts. The extension design followed examination of the first drawing runs. No new tuning on held-out rows was evident in the archived code. These internal split results cannot function as a locked external test. No verified paired webcam and drawing samples were available for combining predictions.

## Attribution and cost

[LightGBM TreeSHAP](../results/flagship/tapping_shap.json) summed to the first-fold output with maximum residual below 9 × 10⁻¹⁵. The strongest absolute feature remained unchanged in 96.3% of rows after one seeded Gaussian perturbation of 0.01 standardized units. Setting the strongest versus weakest feature to its training mean shifted predictions by 0.275 versus 0.010 rating units on average. This diagnostic uses all 489 feature vectors, including training cases, and cannot measure out-of-sample explanatory validity. [Integrated gradients for the hybrid linear logit](../results/flagship/hybrid_attribution.json) used the analytic path from zero standardized features. Mean absolute block contributions were 0.511 for the raster and 1.167 for dynamics, with completeness residual below 5 × 10⁻¹⁶ on the first held-out fold. These are contributions within one drawing task. No cross-task contribution was estimated.

The first-fold CPU estimator received the same precomputed single row 40 times, checking parity against batch results each time. Median and 95th percentile latency were 65.80 and 199.03 µs for the tapping regressor, 1.99 and 3.29 ms for the SST forest. These figures exclude capture, feature generation and networking. Frozen encoder setup and batch extraction for 75 images took 3.336 seconds. Whole-process resident memory snapshots were 392 MiB at tapping replay and 657 MiB after image extraction. They include libraries, loaded tables and allocator caches. They are neither isolated model sizes nor peak memory estimates. Timings vary with concurrent tasks.

## Reproduction

From the project root, use the [Phase 0 environment](REPRODUCE.md) and trusted original inputs, experiment IDs, manifests, predictions and weights. Hash checks compare exact source file bytes including line endings. The first two commands below require local research assets. The tests use constructed software fixtures only.

```powershell
python -m pip install psutil==7.0.0
python -m evaluation.flagship
python -m evaluation.flagship_splits
python -m pytest -q tests/test_science.py
```

The audit writes aggregate outputs under results/flagship without changing Phase 0 predictions or models. Three software tests passed. Complete retraining is unnecessary for verification of the stored runs.
