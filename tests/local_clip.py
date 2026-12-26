"""Opt-in, network-isolated smoke for an authorized local recording and cached assets."""

import hashlib
import os
from pathlib import Path

from playwright.sync_api import sync_playwright


def run():
    clip = Path(os.environ["NT_TEST_CLIP"])
    base = os.environ.get("APP_URL", "http://127.0.0.1:8041")
    if not base.startswith("http://127.0.0.1:") or not base.split(":")[-1].isdigit():
        raise ValueError("Use a loopback port")
    cache = Path(os.getenv("NT_VISION_CACHE", "scratch"))

    def asset(route):
        url = route.request.url
        if url.startswith(base + "/") and route.request.method == "GET":
            return route.continue_()
        path = cache / hashlib.sha256(url.encode()).hexdigest()
        if not path.is_file() or not url.startswith(
            (
                "https://cdn.jsdelivr.net/",
                "https://storage.googleapis.com/mediapipe-models/",
            )
        ):
            return route.abort()
        mime = (
            "application/wasm"
            if url.endswith("wasm")
            else "application/octet-stream"
            if url.endswith("task")
            else "application/javascript"
        )
        route.fulfill(
            body=path.read_bytes(),
            content_type=mime,
            headers={"Access-Control-Allow-Origin": "*"},
        )

    with sync_playwright() as pw:
        chrome = Path("C:/Program Files/Google/Chrome/Application/chrome.exe")
        browser = pw.chromium.launch(
            executable_path=str(chrome) if chrome.exists() else None
        )
        page = browser.new_page(service_workers="block")
        page.route("**/*", asset)
        page.goto(base + "/#tap")
        page.set_input_files("#clip", clip)
        page.wait_for_function(
            "()=>location.hash==='#draw'||!document.querySelector('#retry')?.hidden",
            timeout=65000,
        )
        if not page.url.endswith("#draw"):
            raise RuntimeError(page.inner_text("#notice"))
        print("Local clip reached drawing")
        browser.close()


if __name__ == "__main__":
    run()
