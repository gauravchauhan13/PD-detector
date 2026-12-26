> Historical verification of the earlier hardened build. See the README for current packaging and limitations.

# NeuroTrace · final scientific and engineering release review

**25 December 2026 · Local candidate only.** Suitable for controlled technical evaluation of movement measurement. No production deployment, GitHub push, clinical release, recruitment or real prospective collection. Preserve the existing production build. Review rights and historical tracked data before publication.

## Decision register

| Component | Status | Evidence and boundary |
|---|---|---|
| Capture, quality, PDF, JSON, history | Verified and operational | Local staging with synthetic browser workflow. Device acceptance still requires the field checklist. |
| Physical webcam, mouse, pen, touch | Requires physical verification | [Acceptance guide](HARDWARE.md). Automated geometry and pointer events do not establish hardware validity. |
| Clinical scores and probabilities | Disabled for scientific safety | 14 source configurations remain offline. No binary or ordinal prediction is served. |
| Confounding controls, attribution and longitudinal statistics | Technically verified but scientifically unvalidated | [Confounding audit](CONFOUNDING.md), [explanations](SCIENTIFIC_VERIFICATION.md) and [prior evaluation](TECHNICAL_REPORT.md). |
| Paired visit contract | Verified and operational | Local research CLI, synthetic transactions only. |
| Confidence weighting, gates and fusion | Experimental | Software fixtures only. Combined output remains null. |
| Learned fusion and external validation | Blocked by data availability | No authorized compatible participant pairs, clinical labels or multi-device holdout. |
| Web service, SQLite migration, local staging | Verified and operational | Health, registry, consent, retention, isolated vault and packaged smoke checks passed. |
| Production-scale quotas, PostgreSQL, Docker execution and remote staging | Blocked by infrastructure | No shared limiter, provisioned database, local Docker engine or approved cloud rollout tested. |

## Architecture and data boundaries

```mermaid
flowchart LR
  A[Camera or local clip] --> B[Browser landmarks and quality]
  D[Pointer events] --> E[Stroke measurements and quality]
  B --> R[Independent movement report]
  E --> R
  R --> L[Optional local history]
  R -->|Consent| P[FastAPI PDF]
  R -->|Consent and bearer key, self-hosted only| V[Vault]
  S[Licensed sources] --> F[Offline grouped experiments]
  F --> G[Aggregate registry with checksum]
  G --> M[Model evidence page]
  W[Approved coded traces] --> C[Local paired workbench]
```

The browser extracts movements and exposes measured quality. FastAPI never loads ML checkpoints. The registry now correctly describes the trajectory-only logistic head as RSS and pressure rate. It previously inherited the image branch description. This correction changes no estimator or metric. [Model cards](../models/research/README.md) and [registry](../dashboard/registry.json) define input and availability. A matching column count cannot establish parity.

## P0 · confounding and compatibility

**The earlier 0.99942 steady spiral mean split AUC is reproducible, with unresolved acquisition confounding.** The [replay](SCIENTIFIC_VERIFICATION.md) used the original 50 splits. The [new controls](../results/confounds/controls.csv) use different, shared, batch/class-stratified five-fold partitions repeated five times. In this design the source pair reached 1.000, batch alone 0.800, acquisition proxies 0.801, time-based radial RSS 0.919 and unit-scale arc-length RSS 0.882. Restricting analysis to the original archive still gave acquisition proxies 0.942. The two RSS arms isolate the change more directly than comparing a single feature to a two-feature forest.

Within PD records, batch prediction reached 0.989 from acquisition proxies, 0.668 from the source pair and 0.559 from normalized RSS. Normalization reduced batch separability in this probe. It does not prove disease specificity. Blank images yielded 0.500. Normalized ink alone reached 0.963. No near-identical pairs met the audit criterion. The new batch contains 36 PD observations and no controls, precluding a two-class transfer estimate. Enrollment, device, reference template and demographic effects cannot be separated. Neither model selection nor retraining on these labels can supply the missing device controls.

[Compatibility tests](../tests/compatibility.mjs) covered 48 simulated camera geometry/rate settings, eight drawing cases and all 14 excluded models. A further 14 fixtures crossed the browser/API boundary with four invalid overrides per fixture. The actual MediaPipe detector advanced a previously accepted authorized local video using cached resources on the hardened package. Earlier checks rejected two clips. These selected recordings have no matching browser reference protocol. No accuracy, acceptance rate or physical hardware result is inferred. There is no verified target-domain cohort to tune adaptation. Maintain native pressure missingness and collect crossed devices first.

## P1 · pairing and performance

The [prior availability review](FLAGSHIP.md#paired-data-and-reliability) checked Roche and Seoul papers, supplements, PPMI access and same-visit linkage. A targeted follow-up across papers, author repositories, Zenodo, PhysioNet and Harvard Dataverse did not establish an accessible compatible pair. [UT-MoDaPark](https://doi.org/10.1038/s41597-026-07903-y) describes mobile drawing traces but does not list a finger tapping module. Its [Dataverse record](https://doi.org/10.7910/DVN/GEKIVC) is a possible drawing transfer lead. The API returned access denied, so file-level license, IDs and rates were not verified. Zero compatible pairs were available locally. The population missingness rate remains unknown. No datasets were linked by filename or label.

The [prospective design](PAIRED_PROTOCOL.md) specifies consent, eligibility, equipment, repeated bilateral acquisition, blinded adjudication, planning assumptions and a locked split. The [workbench](../workbench/README.md) enforces assignment, coded links, duplicate rejection and explicit missingness. Keep simulations separate. No ethics approval, recruitment or automatic authorization is implied.

**Measured cost.** The [loopback worker](../results/flagship/operations.json) reached readiness in 2.79 s. Its first synthetic PDF took 59.4 ms. Warm PDF p50/p95 was 38.1/63.0 ms over eight requests and 76.9/128.8 ms over 16 requests with four clients. Warm readiness and registry medians were 18.6 and 12.6 ms. Peak worker working set was 80.7 MB. Mean CPU over the warm probe was 63.3% of one core. These numbers include local contention. The [simulated browser flow](../results/flagship/browser-final.json) took 13.88 seconds from enable to report including countdown, deliberate invalid cases and automated drawing. Median feature extraction took 1.4 ms for tapping and 11.3 ms for spiral. This excludes live detector latency.

[Cold and warm artifact checks](../results/flagship/model_cost.json) time local first-fold deserialization and batches. The tapping regressor loaded in 218 ms and the steady forest in 15 ms. Their files occupy 124,980 and 7,333 bytes. Thirty repeated warm batches per estimator matched the first output exactly and matched stored held-out predictions within tolerance. Batches differ in size. Separate [single-row timings](SCIENTIFIC_VERIFICATION.md) exclude preprocessing. No full browser disease inference exists to benchmark. Lazy browser capture and offline execution remain appropriate. ONNX, quantization, shared model caching and extra services have no demonstrated benefit for an eligible live estimator.

## P1 · security audit

* **High publication risk** — Existing Git history tracks legacy processed tables, split files and model binaries. The clean publication snapshot explicitly excludes these, vaults, raw traces, patient predictions, participant manifests, credentials, logs and history. Do not publish the working tree wholesale. No history was rewritten. Review any prior remote disclosures separately.
* **Resource protection** — POST bodies require Content-Length and are capped at 256,000 bytes. Sessions and reports require JSON. Per-process 60-second budgets allow 10 account creations, 30 reports and 120 other mutations per connecting client. The in-memory map is bounded. Tests confirm 429 and expiry. Shared NAT, multiple workers and serverless cold starts limit enforcement. Add shared ingress quotas and trusted proxy configuration before public vault use. See [OWASP API4](https://owasp.org/API-Security/editions/2023/en/0xa4-unrestricted-resource-consumption/).
* **Input and access** — Raw media stays local. Size, header, dimensions and decoding gates apply to image/video. Only synthetic or explicitly confirmed PDF summaries and sampled drawing points leave the browser. A direct API caller remains responsible for authorization. Vault saves enforce strict boolean consent, bearer ownership, no demo storage and atomic writes. Server measurements are user-supplied and can never authenticate clinical truth. Dashboard headers restrict framing, scripts, sources and permissions. Network dependencies on the pinned MediaPipe URL and external model host remain. Request logging excludes payloads, query strings and keys. Run without access logs.
* **Data lifecycle** — Keep the vault disabled on public staging. Local profile storage is readable to other profile users. On access, local history expires under its configured window. Set NEUROTRACE_RETENTION_DAYS for vaults and schedule python -m dashboard.retention daily. Use encrypted storage, protect backup copies and restrict exports. Logical deletion and SQLite secure deletion cannot promise physical erasure. Coded research exports remain potentially identifying. Secrets stay out of bundles. Verify SHA-256 from an independently trusted channel before loading anything. Digests are not signatures.
* **Residual dependency finding** — [PyPA audit](../results/flagship/security.json) covered the 24 pinned Python web packages. [Pillow advisory GHSA-rr9w-vmjp-9cg9](https://github.com/advisories/GHSA-rr9w-vmjp-9cg9) affected 13.0.0 with no listed fix at scan time. The server uses ReportLab vector output and does not process client images with ImageMath. Keep that route absent. Recheck before approval, upgrade when patched and retest. This scan covers neither all offline ML dependencies nor external JavaScript. No claim of a vulnerability-free system.

## P2 · verification, packaging and rollback

Full working environment **64 passed** with three dependency warnings. A locked web environment passed 11 targeted tests. A clean research snapshot passed 22 Python checks with two intentional private-data skips and one TestClient warning. All five Node suites, the CI formatting selection, local migration to 002, recorded-video check and packaged Playwright smoke passed. The original DB was left untouched. Gate evidence is indexed in [checks](../results/flagship/checks.json).

Use Python 3.12 and Node 22.17. Run from the project root. In a clean environment use the following steps.

```powershell
python -m pip install -r requirements-release.txt
python -m pip install -r requirements-dev.txt -c requirements-release.txt
python -m playwright install chromium
python -m alembic upgrade head
python -m uvicorn dashboard.main:app --host 127.0.0.1 --port 8041 --no-access-log
```

For optional persistence configure a private DATABASE_URL and credentials outside source. Back up before migration. Revision 002 starts a retention window for existing records. Check /api/v1/health, /api/v1/ready, /api/v1/models and /api/v1/registry. See [API and privacy notes](../docs/README.md). For Vercel the generated entry sets NEUROTRACE_LOCAL_ONLY=1. No remote DB or ML artifacts are required. Check logs for elevated 429, 422 or 503 rates without logging user data.

```powershell
python -m pytest -q tests/test_neuro.py tests/test_release.py tests/test_research_fusion.py tests/test_safeguards.py tests/browser_compat.py
foreach ($suite in 'motion','research','compatibility','workbench','workbench-paired') { node "tests/$suite.mjs" }
python deployment/smoke.py
python -m pip install psutil==7.0.0
python -m evaluation.operations scratch/candidate-pcln1fuh/app
python deployment/archive.py scratch/candidate-pcln1fuh/app
python deployment/research_release.py
```

Replace the example app path with the fresh path printed by smoke. Archive generation checks the staged bytes against a new allowlist. Use the 24-file **NeuroTrace-hardened.zip** only for deployment review. Its SHA-256 is `e873eb41430c05c5c2cbcf9925b5bc173210c6031fd05726f2c13345bae2741b`. The separate **NeuroTrace-research.zip** contains source, safe aggregate evidence and SHA256SUMS for technical evaluation. See [notice](../NOTICE.md). No project-wide software license was assumed. Dependency pins are version locks, not signed wheel hashes.

**Approval and rollback.** Keep the existing production alias unchanged. Review the staged package and the advisory first. After approval only, deploy the unpacked web artifact to a separate preview, check browser-only readiness and disabled inference, run synthetic reports and verify no vault access. Require separate production approval before promoting. Record current and previous immutable deployment IDs. On regression restore the previous deployment alias, verify readiness and report download, and freeze writes if a self-hosted schema rollback is involved. Restore the tested backup in isolation before returning vault traffic. Never run a destructive downgrade automatically.

## Reproducibility checklist

1. Verify archive SHA-256 and bundled SHA256SUMS. Review [citation and attribution](../NOTICE.md), [references](../docs/research/REFERENCES.bib), [dataset terms](../datasets/REGISTRY.md) and [protocol](PROTOCOL.md).
2. Follow [environment and acquisition](REPRODUCE.md) in a separate research environment. Generate group manifests locally. Compare split digests in datasets/audit.json and experiments/summary.json. Never redistribute row-level manifests without authorization.
3. Run python -m evaluation.benchmark --fit --figures for a fresh authorized build, or omit both flags with the original trusted private artifacts. Then run python -m evaluation.confounds and python -m evaluation.model_cost. Record environment, failures and any changes in IDs. Computational timing will vary.
4. Compare [ablation and baseline outputs](TABLES.md), [controls](../results/confounds/controls.csv), grouped confidence intervals, calibration and [model cards](../models/research/README.md). Retain the unfavorable results. Do not promote models based on internal discrimination.
5. Repeat hardware verification, privacy review, dependency scanning and external device/site validation. No claim of disease prediction or progression is supported by this release.
