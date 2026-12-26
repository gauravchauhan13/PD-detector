# NeuroTrace engineering notes

[Current release, safeguards and rollback](../reports/FINAL_RELEASE.md) supersede older staging notes.

Start with the [project overview](../README.md), [verification log](PROGRESS.md) and [experiment protocol](EXPERIMENTS.md). Earlier project documents and viva material describe a legacy prototype. Its thresholds, weighted fusion, deployment commands and statements of clinical validity do not apply to NeuroTrace.

## Run and deploy

Python 3.12 and a current Chromium browser were used locally. Run commands from the repository root. Install requirements-release.txt, run alembic upgrade head and launch uvicorn dashboard.main:app --no-access-log. Migrations use DATABASE_URL and default to a file called neurotrace.db in the current directory. A PostgreSQL deployment uses postgresql+psycopg with an encoded password. Run migrations once before multiple workers start.

The Docker image serves the web application and published aggregate metrics. It excludes training data and weights. For Compose, set POSTGRES_PASSWORD to a unique URL-safe value in .env before the first start. The database uses a named volume. Run docker compose down to stop the stack and retain that volume. Bind a TLS reverse proxy to the app for remote access. Use HTTPS for cameras outside localhost.

Set shared edge quotas in addition to per-process limits, enforce ingress limits, document backups and obtain independent privacy review before opening a server vault. POST requests require a content length and are capped at 256,000 bytes. Configure NEUROTRACE_RETENTION_DAYS (90 by default) and schedule python -m dashboard.retention daily. Use an isolated origin. The prototype stores local summaries in localStorage, server summaries in ordinary database rows and access keys only as digests. A lost key cannot be recovered. Disconnecting clears the active key. Deleting saved entries does not erase active tab memory, downloaded exports or backups. Reload to clear tab memory. Do not use identifiable data.

## API

| Route under /api/v1 | Method | Behavior |
|---|---|---|
| health | GET | Check migrated storage |
| models | GET | Check aggregate files and live release status |
| accounts | POST | Create a pseudonymous bearer key, shown once |
| accounts | DELETE | Delete account and its entries |
| ready | GET | Check storage, aggregate registry and assets |
| registry | GET | Offline metadata and hashes, never model files |
| sessions/bundle | POST | Consent-gated atomic save of hands and one drawing |
| sessions | GET, POST | List or upsert a consented summary |
| sessions/{session_id} | DELETE | Delete one owned record |
| report | POST | Render a PDF with an optional previous record of the same task. A drawing can include up to two distinct hand records in the hands array |

Account deletion and all session operations require Authorization with a Bearer key. See /docs for schemas. The report endpoint accepts client measurements, which cannot prove capture authenticity. It rejects mixed synthetic and real comparisons. The app sends no camera frames to FastAPI. Real report generation separately requests permission to transmit measurements and a sampled trajectory. Client notes are omitted. Only capture loads third-party MediaPipe assets. Server logs contain method, status and elapsed time when started as documented.

## Implementation map

- dashboard/main.py, dashboard/reports.py and migrations handle storage, consent, readiness, reports and the public asset allowlist.
- dashboard/static/neuro.html, neuro.css and neuro.mjs implement navigation, theme, session views and the synthetic tour. Inter is bundled with its license.
- motion.mjs owns client signal extraction. capture.mjs handles video frame timestamps, rendering and pointer events. sessions.mjs owns persistence, comparison and export.
- training/compare.py, training/experiment.json and training/train_drawing.py run offline comparisons. evaluation/registry.py and evaluation/explain.py publish verified aggregates and procedural examples.
- tests/browser.py, tests/motion.mjs, tests/test_neuro.py and tests/test_fusion.py cover the new paths and target separation.
- dashboard/api.py retains legacy local endpoints. Its unversioned APIs use a process dictionary and legacy checkpoints. Never deploy this entry point. inference/fusion.py no longer weights different modalities.
- Dockerfile, compose.yaml, .dockerignore, .env.example, requirements files, alembic.ini, ruff.toml and .github/workflows/verify.yml define local and CI environments.

## Verification

Install requirements-dev.txt for web and comparison utility tests. The hosted CI job checks this subset and builds the web image. The legacy suite also requires requirements.txt, model files and a compatible MediaPipe environment. Some legacy tests depend on local dataset paths and can return early on other machines. The browser test uses a fresh browser profile, a local synthetic stream and a substituted hand detector. It does not activate a physical camera. Run it against a local server on port 8041.

```sh
python -m pytest tests/test_neuro.py
node tests/motion.mjs
python -m playwright install chromium
python tests/browser.py
python -m pytest --cov=dashboard --cov=training.compare --cov=features --cov=inference --cov=preprocessing.quality_control
```

Use the final command in the full ML environment. The browser script writes screenshots, a demo GIF and PDF to output/playwright. Review visual changes before updating docs/media.

### Vercel deployment

Run `python deployment/smoke.py` to build and verify a fresh candidate in the printed scratch directory. Use that tested app directory for preview review. Production promotion remains separate. The staging directory contains only the web assets, aggregate experiment summaries, FastAPI and PDF code. Preview mode disables server persistence. Users can save history locally and request transient PDF generation. Use a fresh staging directory on every build.

[Hosted application](https://neurotrace-jet.vercel.app/). The root vercel.json disables [automatic Git deployments](https://vercel.com/docs/project-configuration/git-configuration) because the repository includes offline training dependencies. Use the staged web package for Vercel releases.
