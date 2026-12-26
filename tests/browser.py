"""Run against uvicorn dashboard.main:app."""

import json
import os
import time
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

    benchmark = page.evaluate("""async()=>{
    const {taps,sample,strokes,guide}=await import('/static/motion.mjs');
    const x=sample(), d=guide("Spiral").map((p,i)=>({...p,t:i/75}));
    const bench=fn=>{
        const check=JSON.stringify(fn()),times=[];
        for(let i=0;i<30;i++){
          const start=performance.now(),value=fn();
          times.push(performance.now()-start);
          if(JSON.stringify(value)!==check) throw Error("inconsistent measurement");
        }
        times.sort((a,b)=>a-b);return {median_ms:times[15],p95_ms:times[28]};
    };
    return {synthetic:true, repeats:30,hand:bench(()=>taps(x)),drawing:bench(()=>strokes(d,"Spiral").metrics),heap_bytes:performance.memory?.usedJSHeapSize??null}
    }""")
    (out / "browser-cost.json").write_text(json.dumps(benchmark, indent=2))
    assert page.locator(".scope button, .scope input").count() == 0
    page.emulate_media(reduced_motion="reduce")
    signal = page.locator("#signal")
    still = signal.evaluate("c => c.toDataURL()")
    page.wait_for_timeout(150)
    assert signal.evaluate("c => c.toDataURL()") == still
    page.emulate_media(reduced_motion="no-preference")
    page.wait_for_function(
        "s => document.querySelector('#signal').toDataURL() !== s", arg=still
    )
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
    page.evaluate("window.workingCamera=navigator.mediaDevices.getUserMedia;void 0")
    for reason, expected in [
        ("NotAllowedError", "permission denied"),
        ("NotFoundError", "No camera found"),
    ]:
        page.evaluate(
            "(why)=>{navigator.mediaDevices.getUserMedia=async()=>{throw new DOMException('fixture',why)}}",
            reason,
        )
        page.click("#enable")
        page.locator("#retry").wait_for()
        assert expected in page.inner_text("#notice")
        page.click("#retry")
    page.evaluate("""() => {
        navigator.mediaDevices.getUserMedia=window.workingCamera;
        window.vfc=HTMLVideoElement.prototype.requestVideoFrameCallback;
        HTMLVideoElement.prototype.requestVideoFrameCallback=undefined
    }""")
    page.click("#enable")
    page.locator("#retry").wait_for()
    assert "timestamps" in page.inner_text("#notice")
    assert page.evaluate("window.testTrack.readyState") == "ended"
    page.click("#retry")
    page.evaluate(
        "HTMLVideoElement.prototype.requestVideoFrameCallback=window.vfc;void 0"
    )
    page.click("#enable")
    page.locator("#record:enabled").wait_for()
    page.evaluate("window.testTrack.dispatchEvent(new Event('ended'))")
    page.locator("#retry").wait_for()
    assert "stopped early" in page.inner_text("#notice")
    page.click("#retry")
    print(
        "PASS permission, absent camera, unavailable timestamps, interruption and retry"
    )
    begin = time.perf_counter()
    page.click("#enable")
    page.click("#record")
    page.locator("#pad").wait_for(timeout=16000)
    assert page.evaluate("window.testTrack.readyState") == "ended"
    shot("drawing-start")
    page.click('summary:has-text("Inspect a separate image")')
    page.click("#analyze")
    page.get_by_text("Invalid drawing", exact=False).wait_for()
    assert page.url.endswith("#draw")
    page.set_input_files(
        "#image", {"name": "broken.png", "mimeType": "image/png", "buffer": b"bad"}
    )
    page.get_by_text("Choose a valid PNG", exact=False).wait_for()
    page.set_input_files("#image", "dashboard/static/bench/spiral.png")
    page.get_by_text("dark pixels", exact=False).wait_for()
    # Inject synthetic events on the real canvas. Chromium reserves pointer capture
    # for trusted hardware events, so stub that one call only during injection.
    for kind, device in [("Spiral", "touch"), ("Wave", "pen")]:
        page.select_option("#kind", kind)
        page.evaluate(
            """async ([kind,device])=>{
            const {guide}=await import("/static/motion.mjs");
            const c=document.querySelector("#pad"),b=c.getBoundingClientRect();
            c.setPointerCapture=()=>{};
            try{
                const points=guide(kind);
                points.forEach(({x,y},i)=>{
                    const e=new PointerEvent(i?"pointermove":"pointerdown",{isPrimary:true,pointerId:8,pointerType:device,clientX:b.left+x*b.width/500,clientY:b.top+y*b.height/500,pressure:device==="pen"?.2+i/1000:.5});
                    Object.defineProperty(e,"timeStamp",{value:100+i*10});
                    c.dispatchEvent(e);
                });
                c.dispatchEvent(new PointerEvent("pointerup",{pointerId:8,pointerType:device}));
            }finally{delete c.setPointerCapture;}
        }""",
            [kind, device],
        )
        page.click("#analyze")
        page.click('main a[href="#results"]')
        page.click("summary:has-text('Recording quality')")
        with page.expect_download() as artifact:
            page.click("#researchExport")
        task = json.loads(artifact.value.path().read_bytes())["tasks"][-1]
        assert (
            task["device"] == device
            and task["kind"] == kind
            and task["prediction"] is None
        )
        assert task["quality"]["pressure_available"] == (device == "pen")
        page.evaluate("location.hash='draw'")
        page.locator("#pad").wait_for()
    print("PASS emulated spiral touch and wave pen with quality and abstention")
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
    benchmark["simulated_enable_to_report_seconds"] = time.perf_counter() - begin
    (out / "browser-cost.json").write_text(json.dumps(benchmark, indent=2))
    page.click("summary:has-text('Recording quality')")
    with page.expect_download() as export:
        page.click("#researchExport")
    research = json.loads(export.value.path().read_text())
    assert [t["device"] for t in research["tasks"]] == ["webcam", "mouse"]
    assert all(
        t["prediction"] is None
        and t["validity"] == "measured"
        and "rows" not in t
        and "points" not in t
        for t in research["tasks"]
    )
    assert research["fusion"]["prediction"] is None
    page.click("#saveBtn")
    assert "consent" in page.inner_text("#notice")
    page.check("#consent")
    page.fill("#note", "Mouse test")
    page.click("#saveBtn")
    assert page.evaluate(
        """JSON.parse(localStorage.getItem('nt.saved')).every(r=>r.protocol==='nt-motion-2'&&r.model==='none')"""
    )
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
