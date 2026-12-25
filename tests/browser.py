"""Run against uvicorn dashboard.main:app."""

import os
from io import BytesIO
from pathlib import Path

from PIL import Image
from playwright.sync_api import sync_playwright

out = Path("output/playwright")
out.mkdir(parents=True, exist_ok=True)
with sync_playwright() as pw:
    chrome = Path("C:/Program Files/Google/Chrome/Application/chrome.exe")
    browser = pw.chromium.launch(
        executable_path=str(chrome) if chrome.exists() else None
    )
    page = browser.new_page(viewport={"width": 1360, "height": 960})
    page.set_default_timeout(5000)
    errors = []
    page.on("pageerror", lambda exc: errors.append(str(exc)))
    page.on("console", lambda m: print(m.text) if m.type == "error" else None)
    page.goto(os.getenv("APP_URL", "http://127.0.0.1:8041"))
    page.wait_for_timeout(900)

    def shot(name):
        page.wait_for_timeout(450)
        page.screenshot(path=out / (name + ".png"))
        Image.open(out / (name + ".png")).resize((680, 480)).save(out / "small.png")

    shot("landing")
    print(errors)
    page.get_by_text("Try Interactive Demo", exact=False).click()
    page.wait_for_timeout(800)
    frames = []
    for name, selector in [
        ("tapping", None),
        ("drawing", 'main a[href="#draw"]'),
        ("review", 'main a[href="#review"]'),
        ("report", 'main a[href="#results"]'),
    ]:
        if selector:
            page.click(selector)
        shot(name)
        for i in range(5):
            frames.append(Image.open(BytesIO(page.screenshot())).resize((680, 480)))
            page.wait_for_timeout(120)
    frames[0].save(
        out / "tour.gif", save_all=True, append_images=frames[1:], duration=210, loop=0
    )
    with page.expect_download() as dl:
        page.click("#pdf")
    dl.value.save_as(out / "demo.pdf")
    assert b"/Count 2" in (out / "demo.pdf").read_bytes()

    def menu(name):
        page.click("#more summary")
        page.click(f'nav a[href="#{name}"]')

    menu("models")
    page.select_option("#pace", "2")
    assert "Raw margin" in page.inner_text("#effects")
    page.locator("#pace").scroll_into_view_if_needed()
    shot("shap")
    page.locator("figure").last.scroll_into_view_if_needed()
    shot("gradcam")
    page.click('a[href="#exit"]')
    # Deterministic camera substitute. The browser still processes real video
    # frame callbacks, lighting, countdown, quality gating and shutdown.
    page.route(
        "https://cdn.jsdelivr.net/**",
        lambda route: route.fulfill(
            content_type="text/javascript",
            headers={"Access-Control-Allow-Origin": "*"},
            body="""export const FilesetResolver={forVisionTasks:async()=>({})}
        export const HandLandmarker={createFromOptions:async()=>({
          close(){},detectForVideo(video){
          const points=Array.from({length:21},()=>({x:.5,y:.55}))
          points[0]={x:.5,y:.85}
          points[8]={x:.5,y:.38+.12*Math.cos(video.currentTime*4*Math.PI)}
          return {landmarks:[points],handedness:[[{categoryName:'Right',score:.98}]]}
          }})}""",
        ),
    )
    page.evaluate("""() => {
     navigator.mediaDevices.getUserMedia=async()=>{
      const c=document.createElement('canvas')
      c.width=c.height=320
      const ctx=c.getContext('2d')
      const timer=setInterval(()=>{ctx.fillStyle='#888';ctx.fillRect(0,0,320,320)},33)
      const stream=c.captureStream(30)
      window.testTrack=stream.getVideoTracks()[0]
      return stream
     }
    }""")
    page.click('main a[href="#dashboard"]')
    shot("hand-start")
    page.click("#enable")
    page.click("#record")
    page.locator("#pad").wait_for(timeout=16000)
    assert page.evaluate("window.testTrack.readyState") == "ended"
    shot("drawing-start")
    page.click('summary:has-text("Inspect a separate image")')
    page.set_input_files("#image", "dashboard/static/bench/spiral.png")
    page.get_by_text("dark pixels", exact=False).wait_for()
    page.select_option("#kind", "Line")
    box = page.locator("#pad").bounding_box()
    page.mouse.move(box["x"] + 40, box["y"] + box["height"] / 2)
    page.mouse.down()
    page.mouse.move(
        box["x"] + box["width"] - 40, box["y"] + box["height"] / 2, steps=50
    )
    page.mouse.up()
    page.click("#analyze")
    page.click('main a[href="#results"]')
    assert "Right hand" in page.inner_text("main")
    page.click("#saveBtn")
    assert "consent" in page.inner_text("#notice")
    page.check("#consent")
    page.fill("#note", "Mouse test")
    page.click("#saveBtn")
    menu("history")
    page.get_by_text("Mouse test").first.wait_for()
    assert page.get_by_text("Mouse test").count() == 2
    assert "Synthetic" not in page.inner_text("main")
    page.click("#theme")
    page.set_viewport_size({"width": 390, "height": 844})
    for name in [
        "home",
        "demo",
        "draw",
        "review",
        "results",
        "compare",
        "models",
        "settings",
    ]:
        page.evaluate("name=>location.hash=name", name)
        page.wait_for_timeout(400)
        assert page.evaluate("document.documentElement.scrollWidth<=innerWidth"), name
    print(errors)
    assert not errors
    browser.close()
