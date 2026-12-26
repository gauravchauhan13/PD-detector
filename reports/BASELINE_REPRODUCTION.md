# Baseline reproduction record

[Published anchors and measured results](TABLES.md) are generated from [transcribed table cells](../configs/published.csv) and the saved predictions. These are method reconstructions. Differences in training data preparation, exclusions and split generation prevent a direct head-to-head ranking with the papers. See the [pre-fit protocol](PROTOCOL.md) and [audit](../datasets/REGISTRY.md).

## Hand ratings

[Islam et al., Table 3 and supplementary settings](https://doi.org/10.1038/s41746-023-00905-9) report 0.5802 MAE and 50.92% accuracy. The [source release](https://github.com/ROC-HCI/finger-tapping-severity) begins downstream of video processing. We recovered 489 feature rows and 241 author-derived groups for 250 reported enrollees. Six groups have four records. Matching demographic fields cannot establish identity. We retained the source grouping rule and left each group out once. Upstream cohort-level correlation filtering and published parameter selection remain possible sources of optimism. No specialist videos were reconstructed.

The released script ranks predictors using ratings before its grouped loop. Its elimination package also allows tied ranks at half-width. We did not rerun that contaminated workflow. We eliminated the least used feature under a default single-thread LightGBM regression fit at each step inside each training fold until 22 remained. Then we fitted a scaler and depth-three regressor with 611 trees, learning rate 0.01313 and seed 42. As in the supplied settings, subsample 0.8 with the default zero bagging frequency does not activate stochastic row subsampling. The continuous held-out MAE was 0.6079. Nearest-integer clipped accuracy was 48.88%. Group averaging gave 0.6030 MAE. Group construction, feature ranking, rounding and package versions could all contribute to differences. Their individual effects remain unknown.

## Tablet spirals

[Chandra et al., Table 2 and supplement](https://pmc.ncbi.nlm.nih.gov/articles/PMC8533717/) report 0.999 steady and 0.975 blinking AUC for the pressure and radius residual pair. We reconstructed this pair and three single-feature controls on [ParkinsonHW](https://doi.org/10.24432/C5Q01S). Both templates include movement data. The paper's blinking maximum of 0.996 uses curvature and residuals, outside this reconstruction.

We removed backward times and a duplicate before splitting. Repeated stratified half splits gave 50 estimates per template with 100 trees each. Our mean split AUCs were 0.9994 and 0.9681. All four feature sets per template appear in [the generated comparison](../results/benchmarks/phase0/reproduction.csv). Preselected descriptors came from the publication on this same cohort, so reuse bias remains. We did not repeat a label-based scan of 79 candidates.

Exact source folds, the angle origin and the complete signal implementation were unavailable. We treated ticks as milliseconds, fitted quartic x and y splines with smoothing factor 1000, sampled 1000 times, centered on the first fitted sample and dropped the undefined initial angle. We unwrapped polar angles, fit a line and interpreted the residual statistic as a sum of squares. We counted unsmoothed local pressure maxima per elapsed second. Choices about polar smoothing, center, extrema and residual scaling, different forest software, stratification and exclusion of corrupted traces could affect reproduction. Neither template provides external validation.

## Failure log

The first tapping run ended on an incorrect LightGBM evaluation-history key. The first image run ended when exporting a gradient-tracked tensor. The fixes read the sole recorded series and detach the exported heatmap. No thresholds or settings changed. Restarting the image sequence repeated the trajectory-only fit with identical checkpoint and prediction hashes. The [registry](../models/research/registry.csv) excludes failed and redundant attempts from comparisons. Failed artifacts are unusable.
