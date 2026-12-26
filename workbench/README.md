# Local research workbench

Run with Node 22.17 or newer from the project root. Node 22 may emit an experimental SQLite warning. This CLI has no server and uses the browser's [motion extractor](../dashboard/static/motion.mjs). The operator must have authorized access to each recording. Use a protected local account and encrypted storage. The default private database is `scratch/workbench/research.db`. Set `NT_RESEARCH_DB` to choose a separate file for each study or operator. No remote users or account sharing are supported.

## Workflow

```powershell
$cohort = (node workbench/cli.mjs cohort | ConvertFrom-Json).cohort
$participant = (node workbench/cli.mjs enroll $cohort --consent | ConvertFrom-Json).participant
$instrument = (node workbench/cli.mjs instrument | ConvertFrom-Json).instrument
node workbench/cli.mjs list
node workbench/cli.mjs members $cohort
node workbench/cli.mjs ingest $cohort scratch/visit.json
node workbench/cli.mjs experiments $cohort
node workbench/cli.mjs summary $cohort
node workbench/cli.mjs export $cohort scratch/cohort.json --consent
node workbench/cli.mjs compare
node tests/workbench.mjs
```

Only supply consent flags after verifying the study permits enrollment, processing and the proposed export. Keep any identity crosswalk outside this system. Reuse the generated instrument tag for recordings from the same hardware setup. Generate another when changing hardware.

## Batch format

Use a JSON array containing 1–1,000 recordings, up to 16 MiB. Each object requires the following fields.

| Field | Accepted input |
|---|---|
| participant, instrument | Generated aliases above |
| date | UTC ISO with milliseconds, e.g. `2026-01-01T10:00:00.000Z` |
| consent, synthetic | Boolean true for consent and a boolean identifying simulated versus actual data |
| kind, device | Left or Right with webcam or video. Wave or Spiral with mouse, touch or pen |
| trace | Ordered samples with increasing elapsed seconds `t` |
| retest | Optional boolean. Set true on the second visit only for designated stable-state repeats |

For hands use eight seconds of thumb-to-index distance `d` divided by wrist-to-middle-knuckle distance. Preserve tracking failures as null. Drawing points carry `x` and `y` on the 500-unit square and a `start` boolean for each new stroke including the first sample. Provide optional pressure `p` only when measured by a pen. Use the application's reference curve and sampling conventions. The operator verifies protocol, consent and instrument identity. See the [deterministic integration test](../tests/workbench.mjs) for runnable synthetic examples.

An ingest transaction rejects invalid data, duplicate traces or a repeated participant/time/task key. It records only summaries, private hashes, opaque IDs and a version manifest. The supplied raw file stays under operator control. The summary groups by task, capture device, hardware tag, extraction hash, protocol, model and simulation status. Each participant contributes at most one baseline and one last-minus-first change per measurement. Outputs include participant counts, means, sample SD and linearly interpolated quartiles. Missing endpoints stay excluded. Absolute agreement ICC(A,1) is descriptive, using the first two visits of at least five designated pairs and a positive denominator. Five is a software reporting floor, with no assurance of statistical precision. No progression inference is supported.

The comparison command reads the generated Phase 0 benchmark table grouped by task. It does not score participants. Regenerate the table with [the research pipeline](../reports/REPRODUCE.md). Export creates a new JSON file, rotates all aliases, drops precise dates and record IDs, retains visit order, and prints a SHA-256 digest. Biomarker combinations can still identify people. Review disclosure risk and keep exports private.

Use `node workbench/cli.mjs withdraw $cohort $participant` to delete a participant and associated summaries. SQLite secure deletion is enabled. Batch-level provenance including input hashes remains. The operator must separately manage exports, source files, backups and the retention period for the study database. Never commit any of these files.
## Prospective visits

The [synthetic validation fixture](../tests/workbench-paired.mjs) is an executable input example. Run `node tests/workbench-paired.mjs`. No real participant collection has been performed. Use a separate study database. The following commands require an enrolled alias and a previously specified participant partition.

```powershell
node workbench/cli.mjs paired-assign $cohort $participant train
node workbench/cli.mjs paired-ingest $cohort scratch/visit.json --simulation
node workbench/cli.mjs paired-audit $cohort
```

The allocation is immutable within enrollment. Assign train, validation or test from the approved split manifest. All hands and repeats retain that allocation. This checks alias separation only. Operators must prevent duplicate identities and confirm provenance. No assignment is inferred from filenames or measurements.

Each nt-paired-1 JSON document represents one visit. The participant, sequential ordinal starting at 1, split, synthetic flag, retest flag, consent revision and active permissions to record, link and rate are mandatory. Setup records platform, lighting, camera mounting, resolution, FPS, pointer class and instrument aliases. Both hands require numbered attempts starting at 1. Each attempt includes Tap, Spiral and Wave with date and trace in the format above. Missing equipment, tasks or ratings require a missing field equal to declined, incomplete, quality, technical or unavailable. Never fill missing observations with generated traces. The participant, visit, side and repeat jointly identify a candidate pair. Operators must verify that tasks genuinely occurred in the declared visit with the stated hand.

The separate same-hand tapping target requires two blinded pseudonymous raters with integer scores 0 through 4. Use a third independent adjudicator for disagreement and null adjudication on agreement. Generate rater codes with the instrument command, retaining the mapping separately. Recording authorization requires external ethics approval, documented consent and operator verification. The --approved-study flag only attests to this verification for actual data. Simulation mode rejects actual records.

Visit insertion is transactional. Exact trace reuse, invalid task inputs or incompatible identities reject the visit. The database retains private trace digests, task summaries, coded ratings, visit order and provenance. It omits raw traces and precise visit dates. Ordinary summary and export commands exclude prospective records. The audit shows stratified participant counts, attempts, paired availability and missing reasons without exporting individual ratings. Withdrawal removes visits and trace digests. No fusion is performed.
