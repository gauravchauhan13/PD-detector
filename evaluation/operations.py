"""Loopback-only release performance probes using synthetic measurements."""

import hashlib
import json
import os
import socket
import subprocess
import sys
import time
import urllib.request as http
from concurrent.futures import ThreadPoolExecutor
from math import ceil
from pathlib import Path
from statistics import median

import psutil


def distribution(a):
    return dict(
        n=len(a), median_ms=median(a), p95_ms=sorted(a)[ceil(0.95 * len(a)) - 1]
    )


def main(app):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = str(sock.getsockname()[1])
    base = "http://127.0.0.1:" + port
    records = json.loads(
        subprocess.check_output(["node", "tests/compatibility.mjs", "--json"])
    )

    def sample(r, k):
        return {
            **r,
            "device": "synthetic",
            "synthetic": True,
            "date": "2026-12-25T00:00:00Z",
            "id": f"00000000-0000-4000-8000-{k:012d}",
        }

    hand = next(r for r in records if r["kind"] in ("Left", "Right"))
    trace = next(r for r in records if r["kind"] == "Spiral")
    data = json.dumps(dict(current=sample(trace, 1), hands=[sample(hand, 2)])).encode()

    def probe(route):
        now = time.perf_counter()
        req = http.Request(
            base + "/api/v1/" + route,
            data=data if route == "report" else None,
            headers={"Content-Type": "application/json"},
        )
        with http.urlopen(req, timeout=12) as response:
            content = response.read()
            if route == "report":
                assert content.startswith(b"%PDF")
            if route == "ready":
                assert json.loads(content)["inference"] == "disabled"
        return (time.perf_counter() - now) * 1000

    started = time.perf_counter()
    child = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "uvicorn",
            "api.index:app",
            "--port",
            port,
            "--log-level",
            "error",
        ],
        cwd=app,
        env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1"),
    )
    try:
        proc = psutil.Process(child.pid)
        for _ in range(120):
            try:
                with socket.create_connection(("127.0.0.1", int(port)), 0.2):
                    break
            except OSError:
                time.sleep(0.05)
        result = {
            "startup_to_ready_ms": 0,
            "synthetic": True,
            "lock": hashlib.sha256(
                Path("requirements-release.txt").read_bytes()
            ).hexdigest(),
        }
        probe("ready")
        result["startup_to_ready_ms"] = (time.perf_counter() - started) * 1000
        proc = next(iter(proc.children(recursive=True)), proc)
        result["first_pdf_ms"] = probe("report")
        proc.cpu_percent()
        for name in ("ready", "registry", "report"):
            result[name] = distribution([probe(name) for _ in range(8)])
        with ThreadPoolExecutor(4) as pool:
            result["pdf_concurrent_4"] = distribution(
                list(pool.map(probe, ["report"] * 16))
            )
        result["worker_cpu_percent_one_core"] = proc.cpu_percent()
        mem = proc.memory_info()
        result["worker_rss_bytes"] = mem.rss
        result["worker_peak_bytes"] = getattr(mem, "peak_wset", None)
        print(result, flush=True)
        Path(
            sys.argv[2] if len(sys.argv) > 2 else "results/flagship/operations.json"
        ).write_text(json.dumps(result, indent=2))
    finally:
        child.terminate()
        child.wait()


if __name__ == "__main__":
    main(Path(sys.argv[1]))
