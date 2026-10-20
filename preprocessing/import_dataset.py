"""Import a DOWNLOADED drawing dataset (HandPD, NewHandPD, Kaggle spiral/wave...) into data/processed/drawing_manifest.csv.
Walks --root recursively. Label comes from any folder name: healthy/control/normal/hc => 0 ; patient/parkinson/pd/pwp => 1.
--task keeps only paths containing that word (e.g. spiral). Subject id is taken from the filename with --regex (group 1),
or use --per_image if the dataset has NO subject ids (WARNING: then the same person may leak across splits).
Re-run with --append to merge several datasets (use different --prefix)."""
import argparse, re
from pathlib import Path
import pandas as pd
ap = argparse.ArgumentParser()
ap.add_argument("--root", required=True); ap.add_argument("--prefix", required=True)
ap.add_argument("--task", default="spiral"); ap.add_argument("--regex", default=r"(\d+)")
ap.add_argument("--per_image", action="store_true"); ap.add_argument("--append", action="store_true")
ap.add_argument("--out", default="data/processed/drawing_manifest.csv"); a = ap.parse_args()
H, P = {"healthy", "control", "controls", "normal", "hc", "healthycontrol"}, {"patient", "patients", "parkinson", "parkinsons", "pd", "pwp"}
rows = []
for p in sorted(Path(a.root).rglob("*")):
    if p.suffix.lower() not in {".png", ".jpg", ".jpeg", ".bmp", ".tif"}: continue
    parts = [x.lower() for x in p.relative_to(a.root).parts[:-1]]
    full_str = p.as_posix().lower()
    if a.task and a.task.lower() != "all" and a.task.lower() not in full_str: continue
    lab = 1 if any(x in P for x in parts) else 0 if any(x in H for x in parts) else None
    if lab is None: print("no class folder, skipped:", p); continue
    if a.per_image: sid = f"{a.prefix}_{p.stem}"
    else:
        m = re.search(a.regex, p.stem)
        if not m: raise SystemExit(f"No subject id in {p.name}; fix --regex or use --per_image")
        sid = f"{a.prefix}_{lab}_{m.group(1)}"
    rows.append({"path": str(p), "subject_id": sid, "label": lab, "dataset": a.prefix})
df = pd.DataFrame(rows)
if df.empty: raise SystemExit("No images found: check --root / --task / folder names")
out = Path(a.out); out.parent.mkdir(parents=True, exist_ok=True)
if a.append and out.exists(): df = pd.concat([pd.read_csv(out), df]).drop_duplicates("path")
df.to_csv(out, index=False)
print(df.groupby(["dataset", "label"]).agg(images=("path", "count"), subjects=("subject_id", "nunique")))
if a.per_image: print("WARNING: per-image subject ids => possible patient leakage; report this limitation.")
