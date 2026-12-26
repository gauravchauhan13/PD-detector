"""Download only public research inputs. No execution of third-party code."""

from pathlib import Path
import hashlib, json, urllib.request as http

RAW = Path("datasets/private")
sources = {
    "uci395.zip": "https://archive.ics.uci.edu/static/public/395/parkinson%2Bdisease%2Bspiral%2Bdrawings%2Busing%2Bdigitized%2Bgraphics%2Btablet.zip",
    **{
        name: "https://raw.githubusercontent.com/ROC-HCI/finger-tapping-severity/main/"
        + name
        for name in [
            "LICENSE",
            "model_training.py",
            "severity_dataset_dropped_correlated_columns.csv",
            "fingertapping_features_severity_diagnosis_June13_2023.csv",
        ]
    },
}


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def acquire():
    RAW.mkdir(exist_ok=True, parents=True)
    lock = Path("datasets/checksums.json")
    known = json.loads(lock.read_text()) if lock.exists() else {}
    actual = {}
    for name, url in sources.items():
        path = RAW / name
        if not path.exists():
            blob = http.urlopen(url, timeout=95).read()
            if name in known and hashlib.sha256(blob).hexdigest() != known[name]:
                raise ValueError("Source changed " + name)
            path.write_bytes(blob)
        actual[name] = digest(path)
        if name in known and actual[name] != known[name]:
            raise ValueError("Mismatch " + name)
        print(name, path.stat().st_size, flush=True)
    if not lock.exists():
        lock.write_text(json.dumps(actual, indent=2))


if __name__ == "__main__":
    acquire()
