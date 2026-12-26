"""Single local entry point for replay and optional fresh fitting."""

import argparse
import subprocess
import sys


def command(module, *args):
    subprocess.run([sys.executable, "-m", module, *args], check=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument(
        "--fit",
        action="store_true",
        help="Train new runs on the audited releases in a clean workspace",
    )
    cli.add_argument(
        "--figures", action="store_true", help="Regenerate Phase 0 tables and plots"
    )
    options = cli.parse_args()
    if options.fit:
        command("datasets.audit")
        for task in ("tap", "sst", "dst"):
            command("training.phase0", task)
        for variant in ("all53", "timing"):
            command("training.phase0", "tap", "--variant", variant)
        command("training.spatial")
    if options.fit or options.figures:
        for module in ("phase0", "curves", "index_phase0", "pressure_windows"):
            command("evaluation." + module)
    for module in ("flagship", "flagship_splits", "flagship_ig", "release_registry"):
        command("evaluation." + module)
