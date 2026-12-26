"""Exercise a fresh allowlisted candidate on an ephemeral loopback port."""

import json
import os
import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

root = Path(__file__).resolve().parents[1]
py = sys.executable
app = Path(
    subprocess.check_output([py, "deployment/prepare.py"], cwd=root, text=True).strip()
)
with socket.socket() as s:
    s.bind(("127.0.0.1", 0))
    port = str(s.getsockname()[1])
url = "http://127.0.0.1:" + port
server = subprocess.Popen(
    [py, "-m", "uvicorn", "api.index:app", "--port", port, "--no-access-log"], cwd=app
)
try:
    for _ in range(60):
        try:
            with urllib.request.urlopen(url + "/api/v1/ready", timeout=2) as r:
                ready = json.load(r)
            break
        except OSError:
            time.sleep(0.25)
    else:
        raise RuntimeError("Staging did not become ready")
    assert ready["storage"] == "browser" and ready["inference"] == "disabled"
    print(app, ready, flush=True)
    subprocess.run(
        [py, "tests/browser.py"],
        cwd=root,
        env=dict(os.environ, APP_URL=url),
        check=True,
    )
finally:
    server.terminate()
    server.wait(timeout=10)
