"""Run from the extracted source folder. Use only trusted input files."""

import subprocess as sp, sys, os, shutil
from pathlib import Path

os.chdir(Path(__file__).resolve().parents[1])


def run(*args):
    sp.run(args, check=True)


def py(k):
    run(sys.executable, "scripts/" + k + ".py")


if "--regenerate" in sys.argv:
    for k in ["figures", "tables", "summary"]:
        py(k)
for k, name in [("main", "IEEE-Paper"), ("supplement", "Supplementary")]:
    args = [
        os.environ.get("TECTONIC", "tectonic"),
        "--untrusted",
        "--keep-intermediates",
        "--keep-logs",
    ]
    if "--cached" in sys.argv:
        args.append("--only-cached")
    run(*args, k + ".tex")
    shutil.copyfile(k + ".pdf", "NeuroTrace-" + name + ".pdf")
py("verify")
