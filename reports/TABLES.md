# Generated evidence tables

Different protocols prevent direct ranking against published values. Refer to the [reproduction notes](BASELINE_REPRODUCTION.md).

## Published anchors and reconstruction

| source | task | variant | metric | published | reconstruction |
|---|---|---|---|---|---|
| NT01 Table 3 | tap | nested22 | mae | 0.5802 | 0.6079 |
| NT01 Table 3 | tap | nested22 | accuracy | 0.5092 | 0.4888 |
| NT05 Table 2 | sst | r2 | mean_split_auc | 0.9100 | 0.8749 |
| NT05 Table 2 | sst | rss | mean_split_auc | 0.8870 | 0.9177 |
| NT05 Table 2 | sst | pressure | mean_split_auc | 0.9340 | 0.9633 |
| NT05 Table 2 | sst | rss+pressure | mean_split_auc | 0.9990 | 0.9994 |
| NT05 Table 2 | dst | r2 | mean_split_auc | 0.9060 | 0.8926 |
| NT05 Table 2 | dst | rss | mean_split_auc | 0.9560 | 0.9098 |
| NT05 Table 2 | dst | pressure | mean_split_auc | 0.7790 | 0.8547 |
| NT05 Table 2 | dst | rss+pressure | mean_split_auc | 0.9750 | 0.9681 |

## Internal performance

Intervals cover the named primary metric on per-record predictions. Masked values use that metric. See the [technical report](TECHNICAL_REPORT.md) for the coverage, masking and resampling definitions.

| task | variant | accuracy | specificity | primary_metric | mae | qwk | roc_auc | low | high | masked | brier | ece |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| sst | rss+pressure | 0.9867 | 0.9333 | roc_auc | — | — | 1.0000 | 1.0000 | 1.0000 | 0.8989 | 0.0132 | 0.0421 |
| sst | rss | 0.9200 | 0.6667 | roc_auc | — | — | 0.9411 | 0.8811 | 0.9867 | 0.9411 | 0.0717 | 0.0914 |
| sst | r2 | 0.9200 | 0.6000 | roc_auc | — | — | 0.9289 | 0.8578 | 0.9800 | 0.9289 | 0.0725 | 0.0657 |
| sst | pressure | 0.9867 | 0.9333 | roc_auc | — | — | 0.9544 | 0.8550 | 1.0000 | 0.5122 | 0.0234 | 0.0355 |
| sst | trajectory | 0.8800 | 0.9333 | roc_auc | — | — | 0.9644 | 0.8799 | 1.0000 | 0.8367 | 0.0833 | 0.1953 |
| sst | raster | 0.8400 | 0.7333 | roc_auc | — | — | 0.9067 | 0.8067 | 0.9800 | 0.9067 | 0.1334 | 0.2207 |
| sst | hybrid | 0.9200 | 0.9333 | roc_auc | — | — | 0.9844 | 0.9467 | 1.0000 | 0.9122 | 0.0627 | 0.1649 |
| dst | rss+pressure | 0.9143 | 0.7333 | roc_auc | — | — | 0.9697 | 0.9309 | 0.9952 | 0.9491 | 0.0553 | 0.0740 |
| dst | rss | 0.8714 | 0.8000 | roc_auc | — | — | 0.9273 | 0.8630 | 0.9794 | 0.9273 | 0.0905 | 0.0924 |
| dst | r2 | 0.8000 | 0.6000 | roc_auc | — | — | 0.9176 | 0.8497 | 0.9721 | 0.9176 | 0.1027 | 0.1199 |
| dst | pressure | 0.8857 | 0.6000 | roc_auc | — | — | 0.8861 | 0.7733 | 0.9661 | 0.4727 | 0.0960 | 0.0842 |
| tap | nested22 | 0.4888 | — | mae | 0.6079 | 0.5346 | — | 0.5623 | 0.6545 | 0.6929 | — | — |
| tap | all53 | 0.4928 | — | mae | 0.6004 | 0.5423 | — | 0.5544 | 0.6494 | 0.6805 | — | — |
| tap | timing | 0.3885 | — | mae | 0.7342 | 0.2822 | — | 0.6832 | 0.7878 | 0.7342 | — | — |

## Paired differences

| task | variant | reference | metric | delta | low | high |
|---|---|---|---|---|---|---|
| sst | rss | rss+pressure | roc_auc | -0.0589 | -0.1189 | -0.0133 |
| sst | r2 | rss+pressure | roc_auc | -0.0711 | -0.1422 | -0.0200 |
| sst | pressure | rss+pressure | roc_auc | -0.0456 | -0.1450 | 0.0000 |
| sst | trajectory | rss+pressure | roc_auc | -0.0356 | -0.1201 | 0.0000 |
| sst | raster | rss+pressure | roc_auc | -0.0933 | -0.1933 | -0.0200 |
| sst | hybrid | rss+pressure | roc_auc | -0.0156 | -0.0533 | 0.0000 |
| sst | hybrid | raster | roc_auc | 0.0778 | -0.0100 | 0.1889 |
| sst | hybrid | trajectory | roc_auc | 0.0200 | 0.0000 | 0.0700 |
| dst | rss | rss+pressure | roc_auc | -0.0424 | -0.0958 | -0.0012 |
| dst | r2 | rss+pressure | roc_auc | -0.0521 | -0.1152 | -0.0085 |
| dst | pressure | rss+pressure | roc_auc | -0.0836 | -0.1843 | -0.0145 |
| tap | all53 | nested22 | mae | -0.0074 | -0.0212 | 0.0069 |
| tap | timing | nested22 | mae | 0.1263 | 0.0811 | 0.1731 |

## Computational costs

Median model call time per row in microseconds excludes preprocessing and CNN extraction. File sizes are bytes. Elapsed times are seconds and include CPU contention.

| id | median_us | checkpoint_bytes | seconds |
|---|---|---|---|
| 20261225T172218-sst-rss+pressure-517377 | 52.8092 | 7333 | 7.7650 |
| 20261225T172226-sst-rss-da8e56 | 54.3421 | 6391 | 4.7970 |
| 20261225T172230-sst-r2-dc357c | 53.7342 | 6453 | 4.8130 |
| 20261225T172235-sst-pressure-538ad3 | 53.9776 | 7437 | 4.8290 |
| 20261225T172650-sst-trajectory-6666db | 2.8421 | 830 | 3.6870 |
| 20261225T172654-sst-raster-4b55ec | 7.2000 | 38309 | 7.7030 |
| 20261225T172702-sst-hybrid-301036 | 4.8750 | 38401 | 6.4840 |
| 20261225T172243-dst-rss+pressure-27a563 | 70.4414 | 8209 | 7.2970 |
| 20261225T172250-dst-rss-133d47 | 199.6029 | 9511 | 8.1090 |
| 20261225T172258-dst-r2-89870d | 65.1857 | 11856 | 4.8750 |
| 20261225T172303-dst-pressure-4f040b | 57.7143 | 5968 | 4.1870 |
| 20261225T172204-tap-nested22-938b28 | 97.7500 | 124980 | 248.8440 |
| 20261225T172615-tap-all53-9b7868 | 124.2500 | 129176 | 30.4370 |
| 20261225T172649-tap-timing-ae94bf | 114.1000 | 123592 | 16.2030 |
