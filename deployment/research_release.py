"""Assemble a source and aggregate evidence snapshot without using git history."""

import hashlib
import json
import zipfile
from pathlib import Path


def build():
    names = Path("deployment/public-files.txt").read_text().splitlines()
    paths = {Path(s) for s in names}
    if len(paths) != len(names) or any(
        p.is_absolute()
        or ".." in p.parts
        or p.as_posix() not in names
        or p.parts[0] in {".git", "scratch", "output", "data", "experiments", ".agents"}
        or p.name.startswith(".env")
        or p.suffix.lower()
        in {
            ".db",
            ".pkl",
            ".pt",
            ".pth",
            ".joblib",
            ".onnx",
            ".pem",
            ".key",
            ".zip",
            ".ipynb",
            ".mp4",
        }
        for p in paths
    ):
        raise ValueError("Unsafe publication manifest")
    files = {}
    for p in sorted(paths):
        if (
            not p.resolve().is_relative_to(Path.cwd())
            or p.is_symlink()
            or p.stat().st_size > 3_000_000
        ):
            raise ValueError(p)
        blob = p.read_bytes()
        if any(
            key in blob
            for key in (
                b"-----BEGIN PRIVATE KEY" + b"-----",
                b"-----BEGIN RSA PRIVATE KEY" + b"-----",
            )
        ):
            raise ValueError(p)
        files[p.as_posix()] = blob
    runs = []
    for row in json.loads(files["dashboard/registry.json"]):
        uid = row["id"]
        source = Path("experiments") / uid / "run.json"
        if source.is_file():
            run = json.loads(source.read_text())
        else:
            saved = json.loads(Path("experiments/summary.json").read_text())
            (run,) = [entry for entry in saved if entry["id"] == uid]
        if run["checkpoint"] != row["sha256"]:
            raise ValueError(uid)
        runs.append(
            {
                k: run[k]
                for k in (
                    "id",
                    "config",
                    "task",
                    "variant",
                    "split",
                    "code",
                    "checkpoint",
                    "predictions",
                    "seconds",
                    "versions",
                )
            }
        )
    files["experiments/summary.json"] = json.dumps(runs, indent=2).encode()
    files["SHA256SUMS"] = "".join(
        hashlib.sha256(v).hexdigest() + "  " + k + "\n"
        for k, v in sorted(files.items())
    ).encode()
    dest = Path("output/NeuroTrace-publication.zip")
    dest.parent.mkdir(exist_ok=True)
    with zipfile.ZipFile(dest, "w") as z:
        for k, v in sorted(files.items()):
            info = zipfile.ZipInfo(k, (2026, 12, 25, 0, 0, 0))
            info.create_system = 3
            z.writestr(info, v, compress_type=zipfile.ZIP_DEFLATED)
    with zipfile.ZipFile(dest) as z:
        assert z.testzip() is None
        for k, v in files.items():
            assert z.read(k) == v
    digest = hashlib.sha256(dest.read_bytes()).hexdigest()
    dest.with_suffix(".sha256").write_text(digest + "  " + dest.name + "\n")
    print(len(files), dest.stat().st_size, digest)


if __name__ == "__main__":
    build()
