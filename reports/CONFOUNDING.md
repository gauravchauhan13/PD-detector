# Steady spiral confounding audit

**Scope.** This diagnostic revisits the [verified 0.99942 AUC](SCIENTIFIC_VERIFICATION.md) using the same [ParkinsonHW archive](../datasets/REGISTRY.md). It tests whether acquisition information alone predicts labels and whether simpler geometry survives normalization. It cannot establish a medical mechanism or browser compatibility. Keep operational disease prediction disabled.

## Controlled comparisons

[Machine-generated metrics](../results/confounds/controls.csv) report mean test-fold AUC, balanced accuracy and Brier score. Minimum and maximum repeat averages describe split sensitivity. Repeats reuse the same people and are dependent. The [manifest](../results/confounds/audit.json) records the code, archive and split hashes, versions and seed. Each arm used an identically configured 100-tree forest across five repeats of five folds with joint label and batch stratification. All input records have distinct source-file participant proxies. The prior benchmark used 50 random half splits. Compare the new arms **within** a scope because the training fraction and held-out records differ from the original benchmark.

### Representation controls

* Source inputs contain the original radial least-squares residual sum and pressure peaks per second. No filename, group, directory, demographic or acquisition metadata is passed to this model. Time, sample density and absolute scale can still affect the derived descriptors.
* Batch is a deliberate directory-only control. Acquisition proxies comprise sample count, duration, mean sampling frequency and longest bounding-box dimension. These include plausible movement effects and cannot be interpreted as pure device signals.
* Timestamped RSS removes pressure. Unit arc RSS also removes explicit timing and absolute scale by centering the bounding box, dividing by longest side and interpolating 1,000 equally spaced points by cumulative path length before the same radial fit. Irregular sampling, jitter and pen lifts can still change curve geometry.
* Foreground-only features use black ink on a blank white canvas, with no reference overlay, encoding metadata or compression. Rasterize normalized coordinates at 224², then pool to 32² ink density. A second arm doubles thickness from 2 to 4 pixels. A third renders directly at 32² with a 1-pixel line, changing resolution and relative width together. Blank is a null check after excluding all ink. The source is numeric, so no original photograph, paper background, JPEG blocks or reference pixels enter the benchmark. Actual camera images and unseen guide geometry remain untested.
* We separately predict batch among participants labeled PD to probe acquisition differences conditional on one class. Accuracy for this endpoint cannot be interpreted as disease discrimination.

## Results and limits

The source forest reached mean AUC 1.000 and balanced accuracy 0.972. The directory alone attained AUC 0.800 and balanced accuracy 0.500 at the unchanged 0.5 threshold. The acquisition proxies reached 0.801. Pressure alone reached 0.966. Removing pressure reduced AUC to 0.919, and normalizing time and size further reduced it to 0.882. The normalized arm retained meaningful internal separation while its balanced accuracy rose from 0.775 to 0.833 relative to timestamped RSS. These observations do not establish portability.

The blank canvas gave 0.500. Ink yielded 0.963, thicker ink 0.959 and low resolution 0.969. The corresponding balanced accuracies differed from 0.755 to 0.853, indicating threshold sensitivity even with relatively stable ranking. These raster controls use retrained forests on pooled pixels. They do not assess the earlier frozen CNN directly.

Within the original 39 records, source and acquisition-only arms still reached AUC 0.993 and 0.942. Among the 60 PD records, acquisition proxies identified collection batch at AUC 0.989, source features at 0.668, ink at 0.724 and normalized geometry at 0.559. Normalization weakened detectable batch information in this particular probe. Differences between groups in duration or geometry may reflect participant characteristics, recording hardware, operator instructions or actual movement. Those contributions are not identifiable here.

For each held-out fold, permuting a feature within batch while preserving the remaining input increased mean Brier loss by 0.044 for radial residuals and 0.106 for pressure. This single seeded permutation per fold suggests pressure reliance. These values are conditional on a specific split protocol and do not establish causality.

The original batch includes all 15 controls. The added batch has 36 PD records and zero controls. Training on the original batch and testing on the added batch yielded sensitivity 36/36 for source, 34/36 for normalized RSS and 32/36 for ink. An always-positive rule would also get 36/36. The reverse direction lacks training controls. Two-class leave-batch-out AUC, specificity and cross-device evaluation remain unavailable. No individual device identifiers, environment logs or linked demographic covariates were verified for these traces.

Among 2,775 retained pairs there were zero identical coordinate streams or standardized rasters. Screening flagged no pair with ink intersection-over-union ≥0.90 or synchronized arc RMS distance ≤1 rendered pixel. Maximum overlap was 0.456 and minimum RMS distance was 2.860 pixels. These heuristic checks may miss rotated copies, repeated participants or device-dependent transformations.

## Decision and reproduction

Restrict all variants to exploratory analysis of this archive. Even the original subset contains strong acquisition-proxy separation. A defensible evaluation needs both classes sampled across acquisition batches and devices, documented operator and template conditions, independently verified participant IDs and a locked external cohort. Reassess normalized geometry alongside the source model on that cohort before choosing a representation.

Run the following after acquiring the checksum-pinned archive per [reproduction instructions](REPRODUCE.md). The audit fits 450 controlled forest folds and three one-direction transfer probes, discards their estimators after scoring and exports only aggregate diagnostics. It does not replace any trained artifact.

```powershell
python -m evaluation.confounds
python -m pytest -q tests/test_confounds.py
```

Two algorithmic tests passed for acquisition normalization, invalid input handling and disjoint stratification.

## Design provenance

[Zech et al.](https://pmc.ncbi.nlm.nih.gov/articles/PMC6219764/) evaluated hospital-specific shortcuts and generalization in another imaging domain. This motivates testing acquisition proxies and source transfer separately. [NT06](https://pmc.ncbi.nlm.nih.gov/articles/PMC9198652/) supplies handwriting-specific transfer evidence. Our arc normalization and controlled rendering are exploratory sensitivity tests. Without crossed devices and labels, reweighting or adversarial domain adaptation cannot identify the missing control distribution.
