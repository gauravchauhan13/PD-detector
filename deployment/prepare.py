"""Stage just the browser app and FastAPI report service for Vercel."""

import json
import tempfile
from pathlib import Path
from shutil import copyfile

root = Path(__file__).resolve().parents[1]
(root / "scratch").mkdir(exist_ok=True)
out = Path(tempfile.mkdtemp(prefix="candidate-", dir=root / "scratch")) / "app"
if out.exists():
    raise SystemExit("Choose a fresh staging directory before packaging.")
(out / "api").mkdir(parents=True)
(out / "dashboard/static/bench").mkdir(parents=True)
for asset in (
    "__init__.py",
    "main.py",
    "registry.json",
    "registry.sha256",
    "static/research.mjs",
    "reports.py",
    "static/neuro.html",
    "static/neuro.css",
    "static/neuro.mjs",
    "static/sessions.mjs",
    "static/motion.mjs",
    "static/capture.mjs",
    "static/inter.woff2",
    "static/inter-license.txt",
    "static/bench/tapping.json",
    "static/bench/drawing.json",
    "static/bench/examples.json",
    "static/bench/gradcam.png",
    "static/bench/processed.png",
    "static/bench/spiral.png",
):
    copyfile(root / "dashboard" / asset, out / "dashboard" / asset)
(out / "api/index.py").write_text(
    'import os\nos.environ["NEUROTRACE_LOCAL_ONLY"] = "1"\nfrom dashboard.main import app as app\n'
)
(out / "requirements.txt").write_text(
    "\n".join(
        line
        for line in (root / "requirements-release.txt").read_text().splitlines()
        if not line.startswith(
            (
                "alembic",
                "psycopg",
                "uvicorn",
                "Mako",
                "MarkupSafe",
                "tzdata",
                "click",
                "h11",
            )
        )
    )
    + "\n"
)
(out / ".python-version").write_text("3.12\n")
(out / "vercel.json").write_text(
    json.dumps(
        {
            "framework": None,
            "functions": {"api/index.py": {"includeFiles": "dashboard/**"}},
            "rewrites": [{"source": "/(.*)", "destination": "/api/index"}],
        },
        indent=2,
    )
)
print(out)
