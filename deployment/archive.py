"""Archive a tested candidate after checking its contents against a fresh allowlist."""

import hashlib
import subprocess
import sys
import zipfile
from pathlib import Path


def members(folder):
    return {
        p.relative_to(folder).as_posix(): p.read_bytes()
        for p in folder.rglob("*")
        if p.is_file() and "__pycache__" not in p.parts
    }


def main():
    candidate = Path(sys.argv[1]).resolve()
    if candidate.name != "app" or candidate.parent.parent != Path("scratch").resolve():
        raise ValueError("Expected a staged candidate")
    reference = Path(
        subprocess.check_output(
            [sys.executable, "deployment/prepare.py"], text=True
        ).strip()
    )
    files = members(reference)
    if files != members(candidate):
        raise ValueError("Staging drift")
    dest = Path("output/NeuroTrace-web-ready.zip")
    dest.parent.mkdir(exist_ok=True)
    with zipfile.ZipFile(dest, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for name, blob in sorted(files.items()):
            entry = zipfile.ZipInfo(name, (2026, 12, 25, 0, 0, 0))
            entry.compress_type = zipfile.ZIP_DEFLATED
            archive.writestr(entry, blob)
    with zipfile.ZipFile(dest) as check:
        assert check.testzip() is None and set(check.namelist()) == set(files)
    value = hashlib.sha256(dest.read_bytes()).hexdigest()
    dest.with_suffix(".sha256").write_text(value + "  " + dest.name + "\n")
    print(len(files), dest.stat().st_size, value)


if __name__ == "__main__":
    main()
