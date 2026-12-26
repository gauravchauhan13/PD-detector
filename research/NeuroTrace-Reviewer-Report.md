# Reviewer assessment · revised research draft

This is a structured internal review. No independent external peer review has occurred.

| Perspective | Concern | Revision in the supplied version | Remaining requirement |
|---|---|---|---|
| IEEE reviewer | The broad title could imply a deployed multimodal diagnostic tool. A list of model scores obscures the question. | Framed the title and abstract around tests of sharing and acquisition. Put the shuffle distribution in the main paper. Moved secondary tables, architecture details and ROC curves to the supplement. | Select a venue and check page count, anonymity, supplemental policy and required disclosures. |
| Biomedical reviewer | Clinical status, self-report, hand severity and tablet class have different meanings. Browser and source tapping mechanics differ. | Identified reference provenance, medication and acquisition risks. Separated palm distance from angle summaries. Identified the missing camera and trajectory join. | Clinical adjudication, medication-stratified external cohort and demographic coverage. |
| ML reviewer | A shared encoder can benefit from fewer parameters or noisy supervision. Same-class pairing would assume the sought equivalence. | Wrote the actual tied-map and within-source loss equations. Documented the target-held-fixed shuffle, the comparator and its limited scope. Distinguished exposure to the second guide from unseen-guide transfer. | A future independent study should lock a model and test site transfer. A new experiment is unnecessary for reporting the current negative controls. |
| Statistical reviewer | Pooled calibrated AUROC, raw fold means and repeated forest means are not interchangeable. Small control counts can make high AP misleading. | Separated estimands. Included intervals, discordances, counts, fixed threshold, tie handling, case mix, match procedure and confidence-selection failure. | Bootstrap intervals do not incorporate model selection, re-training or clustering errors due to uncertain keys. No confirmatory superiority claim is supported. |
| Reproducibility reviewer | Limited primary access, hardware mismatch, participant privacy and missing learning curves limit replication. | Added aggregate inputs, archive checks, citation provenance, tested build scripts, numerical consistency checks, registry references and explicit access boundaries. Removed unsupported training and embedding plots. | Authorized reproduction of training still requires source archives and the controlled research implementation. Validate code release and consent before distribution. |

## Editorial disposition

Suitable for a first faculty methods review. The strongest contribution is the separation of label dependence from parameter sharing and the demonstration of ranking versus specificity under a guide change. External validation is necessary for any stronger clinical claim. A venue may accept a negative methods study without a new cohort, subject to its standards.

Before submission confirm authorship, affiliations, contributions, conflicts, funding, acknowledgments, institutional ethics determination for secondary use, data licenses and redistribution, and the venue's current AI assistance disclosure policy. Confirm bibliographic spelling and verify any additional method claims against primary text. Review the repository and history for privacy before linking publicly. Run the venue's PDF preflight after final edits. Do not list the manuscript as submitted or accepted.

## Prior-art reassessment

The initial framing risked implying that an auxiliary shuffle was a new method. Vadlamudi et al. document that control in another medical domain. The revised paper credits this precedent, the distinct subject-label permutation used in PD, MEM4S, demographic benchmarks, pressure-free cross-device validation and clinical shortcut research. It confines the claim to what these tests revealed on the observed cohorts. No matched-regularization experiment, isolated device effect or verified priority is claimed. The [seven-question comparison](PRIOR_ART_AND_NOVELTY.md) records unresolved access and the empirical versus methodological distinction.
