import { protocol, combined, imageHeader } from "./research.mjs";
import { taps, sample, previewFrames, strokes, guide } from "./motion.mjs";
import { plot, skeleton, trace, pad, camera } from "./capture.mjs";
import {
  historyPage,
  compare,
  settings,
  savePanel,
  report,
} from "./sessions.mjs";
const $ = (id) => document.getElementById(id),
  main = $("content");
const fmt = (n) => Number(n.toFixed(2));
let demo = false,
  real = [],
  examples = [],
  cleanup = () => {},
  raf;
const link = (id, label, primary = false) =>
  `<a class="btn ${primary ? "primary" : ""}" href="#${id}">${label}</a>`;
const heading = (title, sub) => `<h1>${title}</h1><p>${sub}</p>`;
const graph = `<canvas id="signal" aria-label="Time series" width="800" height="160"></canvas>`;
const hand = `<div class="stage"><canvas id="hand" width="440" height="400" aria-label="Hand landmarks"></canvas></div>`;
const art = `<canvas width="500" height="500" id="art" aria-label="Trajectory and reference"></canvas>`;
const notice = '<div id="notice" role="status"></div>';
function metrics(m) {
  return Object.entries(m)
    .map(
      ([k, v]) => `<div class="metric"><span>${k}</span><b>${fmt(v)}</b></div>`,
    )
    .join("");
}
function record(kind, values, extra = {}, synthetic = false, days = 0) {
  return {
    id: crypto.randomUUID(),
    date: new Date(Date.now() - days * 86400000).toISOString(),
    kind,
    values,
    synthetic,
    protocol,
    model: "none",
    device: synthetic ? "synthetic" : "unknown",
    ...extra,
  };
}
function simulate() {
  examples = [1.65, 1.83, 2].map((r, i) => {
    const rows = sample(r);
    return record("Right", taps(rows), { rows }, true, 14 - i * 7);
  });
  const points = guide("Spiral").map(({ x, y }, i) => ({
    x: x + Math.sin(i * 0.4) * (3 + i / 55),
    y: y + 6 * Math.cos(i * 0.3),
    t: i / 75,
  }));
  const drawing = strokes(points, "Spiral");
  examples.push(record("Spiral", drawing.metrics, drawing, true));
}
function play(seconds, render) {
  let start = performance.now(),
    paused = false,
    last = -1;
  function tick(now) {
    const t = ((now - start) / 1000) % seconds;
    if (now - last > 32) {
      render(t);
      last = now;
      if ($("scrub")) $("scrub").value = t;
    }
    raf = requestAnimationFrame(tick);
  }
  raf = requestAnimationFrame(tick);
  if ($("scrub")) {
    const range = $("scrub"),
      button = $("pause");
    range.max = seconds;
    range.oninput = () => {
      cancelAnimationFrame(raf);
      paused = true;
      button.textContent = "Play";
      render(+range.value);
    };
    button.onclick = () => {
      if (!paused) return range.oninput();
      button.textContent = "Pause";
      paused = false;
      start = performance.now() - range.value * 1000;
      tick(performance.now());
    };
  }
}
function home() {
  main.innerHTML = `<section class="hero"><div><div class="kicker">AI-Powered Motor Assessment & Research Platform</div><h1>Two tasks.<br><strong>One report.</strong></h1><p>Tap your fingers for eight seconds, then trace a drawing. Get a report on your movement for Parkinson’s research. This assessment cannot diagnose Parkinson’s disease.</p>
 <div class="row">${link("dashboard", real.length ? "Resume assessment →" : "Start assessment →", true)}${link("demo", "Try Interactive Demo")}</div><br><small>The demo works without a camera or account. <a href="#research">Read the study →</a></small></div>
 <div class="scope"><div class="row between"><b>● &nbsp; Synthetic signal</b><small>RIGHT HAND &nbsp; / &nbsp; 30 FPS</small></div>${hand}<div class="row between"><small>Thumb–index distance</small><b id="readout"></b></div>${graph}<div class="row between"><small>0 s</small><small>8 s</small></div></div></section>
 `;
  const frames = previewFrames();
  const motion = matchMedia("(prefers-reduced-motion: reduce)");
  const chart = $("signal"),
    ctx = chart.getContext("2d");
  const wave = document.createElement("canvas");
  wave.width = chart.width;
  wave.height = chart.height;
  plot(wave, frames);
  const peak = Math.max(...frames.map((r) => r.d));
  function draw(i) {
    const { hand, d, t } = frames[i];
    skeleton($("hand"), hand);
    $("readout").textContent = d.toFixed(2) + " palms";
    const x = (t * chart.width) / 8;
    const y = chart.height - 7 - (d * (chart.height - 14)) / peak;
    ctx.clearRect(0, 0, chart.width, chart.height);
    ctx.drawImage(wave, 0, 0);
    ctx.fillStyle = "#0c233c99";
    ctx.fillRect(x, 0, chart.width - x, chart.height);
    ctx.fillStyle = "#ffa867";
    ctx.fillRect(x - 1, 0, 2, chart.height);
    ctx.beginPath();
    ctx.arc(x, y, 6, 0, Math.PI * 2);
    ctx.fill();
  }
  function start() {
    cancelAnimationFrame(raf);
    if (motion.matches) return draw(110);
    const origin = performance.now();
    let last = -1;
    function frame(now) {
      const i =
        Math.floor((Math.max(0, now - origin) * 30) / 1000) %
        (frames.length - 1);
      if (i !== last) draw(i);
      last = i;
      raf = requestAnimationFrame(frame);
    }
    frame(origin);
  }
  motion.addEventListener("change", start);
  cleanup = () => {
    cancelAnimationFrame(raf);
    motion.removeEventListener("change", start);
  };
  start();
}
function current(list) {
  const hands = ["Left", "Right"]
    .map((k) => list.findLast((r) => r.kind === k))
    .filter(Boolean);
  return { hands, drawing: list.findLast((r) => r.path) };
}
function progress(key) {
  const stages = ["tap", "draw", "review", "results"],
    i = stages.indexOf(key);
  $("tour").innerHTML =
    (demo
      ? '<div class="row between"><b>Synthetic demo · No data saved</b><a href="#exit">Exit demo</a></div>'
      : "") +
    (i < 0
      ? ""
      : '<ol class="steps" aria-label="Assessment progress">' +
        ["Hand", "Drawing", "Analyze", "Report"]
          .map(
            (name, j) =>
              `<li class="${j < i ? "done" : ""}" ${j === i ? 'aria-current="step"' : ""}><span>${j < i ? "✓" : j + 1}</span>${name}</li>`,
          )
          .join("") +
        "</ol>");
}
function review(list) {
  const { hands, drawing: d } = current(list);
  main.innerHTML =
    heading(
      "Ready to analyze",
      "Check both tasks below. You can redo either one before creating your report.",
    ) +
    `
 <section class="grid"><article><div class="row between"><h2>Hand tapping</h2><b>✓ Recorded</b></div>
 ${hands.map((r, i) => `<p>${r.kind} hand · 8 seconds · ${fmt(r.values["Visible (%)"])}% visible</p><canvas id="wave${i}" width="650" height="155" aria-label="Recorded hand movement"></canvas>`).join("")}
 ${link("tap", demo ? "Replay hand" : "Record again")}</article>
 <article><div class="row between"><h2>${d.kind} drawing</h2><b>✓ Recorded</b></div>${art}
 ${link("draw", demo ? "Replay drawing" : "Draw again")}</article></section>
 <div class="row between finish"><small>Analysis runs in this tab. Saving is optional.</small>${link("results", "Analyze & view report →", true)}</div>`;
  hands.forEach((r, i) => plot($("wave" + i), r.rows));
  trace($("art"), d.path, d.kind);
}
function finalReport(list) {
  const { hands, drawing: d } = current(list),
    v = d.values;
  const selection = [...hands, d];
  const research = combined(selection);
  if (research.tasks.some((t) => t.validity === "invalid")) {
    main.innerHTML =
      heading(
        "Recording incomplete",
        "One or more measurements failed validation. Please repeat the affected task.",
      ) +
      link("tap", "Repeat hand") +
      link("draw", "Repeat drawing");
    return;
  }
  const describe = (r) => {
    const m = r.values;
    return `<h3>${r.kind} hand</h3><p>You completed <b>${m.Taps} taps</b> in 8 seconds. The average time between openings was ${Math.round(m["Interval (ms)"])} ms. ${m.Pauses === 0 ? "No long pauses were recorded." : `Long pauses recorded · ${m.Pauses}`}</p><p>The last two openings were ${Math.abs(m["Decrement (%)"]) < 0.5 ? "about the same size as" : Math.abs(Math.round(m["Decrement (%)"])) + "% " + (m["Decrement (%)"] > 0 ? "smaller than" : "larger than")} the first two.</p>`;
  };
  const hz = hands.map((r) => r.values["Frequency (Hz)"]);
  main.innerHTML =
    heading(
      "Motor assessment report",
      (demo ? "Synthetic example" : "Your session") +
        " · " +
        new Date(d.date).toLocaleString(),
    ) +
    `
 <div class="row between finish"><p>Hand tapping and drawing completed</p><button class="primary" id="pdf">Download full report (PDF)</button></div>
 <article class="context"><h2>What this means for Parkinson’s disease</h2><p>The result is inconclusive for Parkinson’s disease. This report describes how evenly you tapped and how you moved while drawing. These tasks alone cannot confirm or rule out Parkinson’s disease. If you’re concerned about changes in movement, share the report with a healthcare professional.</p></article>
 <section class="grid"><article><div class="kicker">01 / Hand tapping</div>${hands.map(describe).join("")}
 ${hands.length === 2 ? `<p>Left and right tapping rates differed by ${fmt((200 * Math.abs(hz[0] - hz[1])) / (hz[0] + hz[1]))}% of their average.</p>` : ""}
 </article><article><div class="kicker">02 / Drawing</div><h3>${d.kind}</h3><p>Your stroke speed averaged <b>${fmt(v["Speed (px/s)"])} pixels per second</b>. ${v.Interruptions === 0 ? "You drew in one continuous stroke." : `You drew in ${v.Interruptions + 1} strokes.`}</p>
 ${"Deviation (px)" in v ? `<p>The average distance from the guide was ${fmt(v["Deviation (px)"])} pixels on a 500-pixel canvas. This measures closeness to the line, even if parts were skipped.</p>` : "<p>Freehand drawing has no reference line.</p>"}</article></section>
 <details><summary>Recording quality and research limitations</summary>
 <p>Protocol ${protocol} · Movement measurements only. Prediction uncertainty is unavailable. Experimental fusion is disabled because the tasks have different prediction targets.</p>
 ${research.tasks.map((t) => `<h3>${t.kind} · ${t.device}</h3><p>${t.modality === "tapping" ? fmt(t.quality.visibility) + "% visible · " + fmt(t.quality.fps) + " frames/s · longest gap " + fmt(t.quality.gap_ms) + " ms" : (t.quality.coverage == null ? "Freehand" : fmt(t.quality.coverage) + "% guide coverage") + " · pressure " + (t.quality.pressure_available ? "recorded" : "unavailable")}.</p><p>${t.limitation}</p>`).join("")}
 ${(d.segments || []).map((stroke, i) => `<p>Stroke ${i + 1} · ${fmt(stroke.length)} px${stroke.rmsError == null ? "" : " · RMS guide error " + fmt(stroke.rmsError) + " px"}</p>`).join("")}
 <button id="researchExport">Download measurements (JSON)</button></details>
 <article><h2>Explore the recordings</h2><div class="row">${selection.map((r, i) => `<button data-index="${i}">${r.kind}${r.rows ? " hand" : " drawing"}</button>`).join("")}</div><div id="detail"></div></article>
 ${notice}<div id="save"></div>
 <div class="row between finish">${link("review", "Back to review")}${demo ? link("exit", "Exit demo") : '<button id="restart">Start a new assessment</button>'}</div>`;
  $("researchExport").onclick = () => {
    const a = document.createElement("a");
    a.href = URL.createObjectURL(
      new Blob([JSON.stringify(research, null, 2)], {
        type: "application/json",
      }),
    );
    a.download = "neurotrace-measurements.json";
    a.click();
    setTimeout(() => URL.revokeObjectURL(a.href), 2000);
  };
  $("pdf").onclick = () => report(d, list, hands);
  if (!demo) {
    savePanel(selection);
    $("restart").onclick = () => {
      if (
        confirm(
          "Clear the current recordings and start again? Saved history will stay intact.",
        )
      ) {
        real = [];
        location.hash = "tap";
      }
    };
  }
  const buttons = [...main.querySelectorAll("[data-index]")];
  buttons.forEach(
    (b, i) =>
      (b.onclick = () => {
        cancelAnimationFrame(raf);
        buttons.forEach((item) =>
          item.setAttribute("aria-pressed", String(item === b)),
        );
        replay(selection[i], $("detail"));
      }),
  );
  buttons[0].click();
}
function demoTask(r) {
  const tap = !!r.rows;
  main.innerHTML =
    heading(
      tap ? "Hand tapping" : "Drawing",
      tap
        ? "Watch eight seconds of simulated finger tapping."
        : "Watch the simulated spiral follow the guide.",
    ) +
    `<div class="row between finish"><small>Step ${tap ? 1 : 2} of 4</small>${link(tap ? "draw" : "review", tap ? "Continue to drawing →" : "Review both tasks →", true)}</div><article id="detail"></article>`;
  replay(r, $("detail"));
}
function replay(r, target) {
  const tap = !!r.rows;
  target.innerHTML = `<div class="grid replay"><div>${tap ? `<div class="scope">${hand}</div>` : art}
 <input type="range" step=".01" id="scrub" aria-label="Replay time"><div class="row"><button id="pause">Pause</button>${tap ? '<b id="count"></b>' : '<button id="heat">Toggle deviation</button>'}</div></div>
 <div><h3>${tap ? "Finger opening over time" : "Drawing speed over time"}</h3>${graph}
 <p>${tap ? "Distance is estimated in palm lengths. Lower rhythm variability means more evenly spaced taps." : "Speed is measured in pixels per second. Warm colors show larger distances from the grey guide."}</p>
 <details><summary>All measurements</summary>${metrics(r.values)}</details></div></div>`;

  let heat = true;
  if (!tap) {
    if (r.kind === "Freehand") {
      $("heat").remove();
      heat = false;
    } else
      $("heat").onclick = () => {
        heat = !heat;
        draw(+$("scrub").value);
      };
  }
  function draw(t) {
    if (tap) {
      const past = r.rows.filter((x) => x.t <= t);
      skeleton($("hand"), past.at(-1)?.hand);
      plot($("signal"), r.rows, t);
      $("count").textContent = taps(past, true) + " openings";
    } else {
      trace($("art"), r.path, r.kind, heat, t);
      plot($("signal"), r.speed, t);
    }
  }
  play((r.rows || r.path).at(-1).t + 0.6, draw);
}
function tapping() {
  main.innerHTML =
    heading(
      "Hand tapping",
      "Hold one hand in view. After the countdown, tap your index finger and thumb together for 8 seconds.",
    ) +
    `
 <section class="grid capture"><article><div class="stage"><video id="feed" muted playsinline></video><canvas id="overlay"></canvas><div id="standby">Camera preview</div></div>
 <div class="row"><button class="primary" id="enable">Enable camera</button><button id="record" disabled>Start 8-second recording</button></div>
 ${notice}<button id="retry" hidden>Try again</button></article>
 <article><h2>Before you start</h2><p>Rest your elbow on a table. Keep your wrist and all fingertips visible in good light.</p>
 <label>Hand <select id="side"><option value="">Auto-detect</option><option>Left</option><option>Right</option></select></label>
 <p>Check the detected hand before recording. Choose the correct side if the camera is mirrored.</p>
 <details><summary>Use a video instead</summary><p>Choose an unmirrored clip of at least 9 seconds. It plays slowly to preserve frames.</p><input aria-label="Hand video" id="clip" type="file" accept="video/*"></details>
 <small>MediaPipe loads from jsDelivr and Google. Video stays in this tab.</small><details id="live"><summary>Live finger opening</summary>${graph}</details>
 ${real.length ? link("draw", "Continue with recorded hand") : ""}</article></section>`;
  $("feed").onplaying = () => {
    $("standby").hidden = true;
    $("enable").hidden = true;
    $("record").classList.add("primary");
    $("live").open = true;
  };
  $("retry").onclick = render;
  cleanup = camera((name, m, rows, device) => {
    real = real.filter((r) => r.kind !== name);
    real.push(record(name, m, { rows, device }));
    location.hash = "draw";
  });
}
function drawing() {
  const names = current(real)
    .hands.map((r) => r.kind.toLowerCase())
    .join(" and ");
  main.innerHTML =
    heading(
      "Drawing",
      "Trace the grey line with your finger, mouse or pen. Start in the center of the spiral and work outward.",
    ) +
    `
 <section class="grid capture"><article><div class="row between"><select aria-label="Reference shape" id="kind"><option>Spiral</option><option>Line</option><option>Wave</option><option>Freehand</option></select><button id="clear">Clear drawing</button></div>
 <canvas width="500" height="500" id="pad" aria-label="Draw here"></canvas>${notice}<button id="analyze" class="primary">Review both tasks →</button></article>
 <article><div class="kicker">✓ Hand tapping complete</div><h2>Recorded ${names} hand${names.includes("and") ? "s" : ""}</h2><p>One hand is enough. You can record the other hand before you draw.</p>${link("tap", "Add or redo a hand")}
 <details><summary>Inspect a separate image</summary><p>Check ink coverage only. A picture has no stroke timing. Draw on the canvas for your report.</p><label>PNG or JPEG · up to 5 MB<input type="file" id="image" accept="image/png,image/jpeg"></label><p id="ink" role="status"></p><canvas id="preview"></canvas></details></article></section>`;
  const instructions = main.querySelector("p");
  $("kind").addEventListener(
    "change",
    () =>
      (instructions.textContent = {
        Spiral: "Start in the center and trace outward.",
        Line: "Trace the line from left to right.",
        Wave: "Follow the wave from left to right.",
        Freehand: "Draw freely inside the square.",
      }[$("kind").value]),
  );
  pad((kind, data, device) => {
    real = real.filter((r) => r.rows);
    real.push(record(kind, data.metrics, { ...data, device }));
    location.hash = "review";
  });
  $("image").onchange = async (e) => {
    const f = e.target.files[0],
      canvas = $("preview"),
      msg = $("ink");
    canvas.width = 0;
    try {
      if (!f || !["image/png", "image/jpeg"].includes(f.type) || f.size > 5e6)
        throw Error();
      await imageHeader(f);
      const img = await createImageBitmap(f);
      const scale = Math.min(1, 600 / Math.max(img.width, img.height));
      canvas.width = img.width * scale;
      canvas.height = img.height * scale;
      const c = canvas.getContext("2d");
      c.fillStyle = "white";
      c.fillRect(0, 0, canvas.width, canvas.height);
      c.drawImage(img, 0, 0, canvas.width, canvas.height);
      img.close();
      const data = c.getImageData(0, 0, canvas.width, canvas.height).data;
      let dark = 0;
      for (let i = 0; i < data.length; i += 4)
        if (data[i] + data[i + 1] + data[i + 2] < 450) dark++;
      const ratio = (400 * dark) / data.length;
      msg.textContent =
        ratio < 0.1 || ratio > 60
          ? "Check contrast or crop and retry."
          : fmt(ratio) + "% dark pixels in preview";
    } catch {
      msg.textContent = "Choose a valid PNG or JPEG up to 5 MB.";
    }
  };
}
async function explanations(tables) {
  const data = await (await fetch("/static/bench/examples.json")).json();
  if (!tables.isConnected) return;
  tables.parentElement.insertAdjacentHTML(
    "beforeend",
    `<article><div class="kicker">Synthetic example · XGBoost</div><h2>What moves the model output?</h2><p>Explore ten idealized openings with unit amplitude and no pauses. TreeSHAP shows how each feature shifts the raw motor-item margin from the model baseline. Positive values push toward a nonzero rating. These inputs are illustrative and may be outside training conditions.</p><label>Opening rate <select id="pace">${data.rows.map((r, i) => `<option value="${i}">${r.hz} Hz</option>`).join("")}</select></label><div id="effects"></div><p>Contributions are in raw log-odds before calibration. No disease inference.</p></article>
 <article><div class="kicker">Synthetic spiral · archived EfficientNet-B0</div><h2>Grad-CAM activation</h2><p>Warm regions contribute to the positive image logit. The overlay uses the preprocessed crop. This illustration cannot validate the model or establish a medical cause.</p>
 <div class="trio"><figure><img src="/static/bench/spiral.png" alt="Original generated spiral"><figcaption>Original</figcaption></figure><figure><img src="/static/bench/processed.png" alt="Cropped input"><figcaption>Model input</figcaption></figure><figure><img src="/static/bench/gradcam.png" alt="Grad-CAM superimposed on model input"><figcaption>Activation</figcaption></figure></div></article>`,
  );
  $("pace").onchange = () => {
    const row = data.rows[$("pace").value],
      items = Object.entries(row.effects).sort(
        (a, b) => Math.abs(b[1]) - Math.abs(a[1]),
      );
    const max = Math.abs(items[0][1]);
    $("effects").innerHTML =
      `<p>Baseline ${fmt(row.base)} · Raw margin ${fmt(items.reduce((s, [, v]) => s + v, row.base))}</p>` +
      items
        .filter(([, v]) => v)
        .map(
          ([key, v]) =>
            `<div class="row between"><span>${key.slice(3).replaceAll("_", " ")}</span><b>${v > 0 ? "+" : ""}${v.toFixed(3)}</b></div><span class="bar" style="background:${v > 0 ? "#119887" : "#558fda"};margin-left:${v > 0 ? 50 : 50 - (49 * Math.abs(v)) / max}%;width:${(49 * Math.abs(v)) / max}%"></span>`,
        )
        .join("");
  };
  $("pace").onchange();
}

async function models() {
  main.innerHTML =
    heading(
      "Model performance",
      "These models were trained and evaluated offline. The experimental camera and tablet models are unavailable for browser predictions. Combining hand and drawing scores remains unvalidated.",
    ) +
    '<section class="grid" id="tables"></section>' +
    notice;
  const tables = $("tables");
  try {
    for (const name of ["tapping", "drawing"]) {
      const data = await (
        await fetch("/static/bench/" + name + ".json")
      ).json();
      if (!tables.isConnected) return;
      tables.insertAdjacentHTML(
        "beforeend",
        `<article><div class="kicker">${name}</div><h2>${data.target}</h2><p>${data.subjects.join(" / ")} training, calibration and test groups. ${name === "drawing" ? "Inferred IDs only. Exploratory mixed-task results." : "HUBU-FIS_FT · zero is a motor rating only."}</p>
 ${Object.entries(data.results)
   .map(
     ([model, r]) =>
       `<details><summary>${model} · ${r.mae != null ? "MAE " + fmt(r.mae) : fmt(r.accuracy * 100) + "% accuracy"}</summary>${metrics(Object.fromEntries(Object.entries(r).filter(([, v]) => typeof v === "number")))}<p>95% grouped bootstrap interval · ${(r.mae_ci || r.accuracy_ci).map(fmt).join(" – ")}</p><small>Observed rows × predicted columns</small><pre>${r.matrix.map((x) => x.join("   ")).join("\n")}</pre></details>`,
   )
   .join("")}</article>`,
      );
      if (name === "tapping") {
        const charts = {
          "TreeSHAP · mean absolute margin contribution":
            data.results.XGBoost.mean_abs_shap,
          "Forest · impurity importance": data.results.Forest.importance,
        };
        tables.insertAdjacentHTML(
          "afterend",
          `<article><h2>Feature attribution</h2><select id="importance" aria-label="Importance method">${Object.keys(
            charts,
          )
            .map((k) => `<option>${k}</option>`)
            .join(
              "",
            )}</select><p>Global model behavior. Attribution does not establish medical causation.</p><div id="bars"></div></article>`,
        );
        if (!tables.isConnected) return;
        $("importance").onchange = () => {
          const entries = Object.entries(charts[$("importance").value]).sort(
            (a, b) => b[1] - a[1],
          );
          $("bars").innerHTML = entries
            .slice(0, 8)
            .map(
              ([k, v]) =>
                `<div class="row between">${k.slice(3).replaceAll("_", " ")}<b>${v.toFixed(3)}</b></div><span class="bar" style="width:${(100 * v) / entries[0][1]}%"></span>`,
            )
            .join("");
        };
        $("importance").onchange();
      }
    }
    await explanations(tables);
    const catalog = await (await fetch("/api/v1/registry")).json();
    if (!tables.isConnected || !Array.isArray(catalog)) return;
    tables.insertAdjacentHTML(
      "beforebegin",
      `<article><div class="kicker">Offline verification</div><h2>Research models</h2><p>Scores apply to the source recordings only. One tablet batch contained only Parkinson’s cases. Recording conditions may affect these results.</p>
    ${catalog.map((m) => `<details><summary>${m.task.toUpperCase()} · ${m.variant} · ${m.task === "tap" ? "Hand rating MAE " + m.metrics.mae.toFixed(3) : "Mean split AUC " + m.mean_split.roc_auc.toFixed(4)}</summary><p>${m.dataset} · ${m.target} · ${m.status}</p><p>${m.compatibility}</p><small style="overflow-wrap:anywhere">${m.id} · SHA-256 ${m.sha256}</small></details>`).join("")}</article>`,
    );
  } catch {
    if (tables.isConnected)
      $("notice").textContent = "Experiment metadata unavailable.";
  }
}
function render() {
  cancelAnimationFrame(raf);
  cleanup();
  cleanup = () => {};
  let key = location.hash.slice(1) || "home";
  if (key === "demo") {
    demo = true;
    simulate();
    key = "tap";
  }
  if (key === "home" || key === "exit") {
    demo = false;
    examples = [];
    if (key === "exit") history.replaceState(null, "", "#home");
  }
  const list = demo ? examples : real;
  const session = current(list);
  if (key === "dashboard")
    key = session.drawing ? "results" : session.hands.length ? "draw" : "tap";
  if (["review", "results"].includes(key) && !session.drawing) key = "draw";
  if (key === "draw" && !session.hands.length) key = "tap";
  if (
    key !== location.hash.slice(1) &&
    location.hash &&
    location.hash !== "#demo"
  )
    history.replaceState(null, "", "#" + key);
  progress(key);
  $("more").open = false;
  const pages = {
    home,
    tap: () => (demo ? demoTask(session.hands[0]) : tapping()),
    draw: () => (demo ? demoTask(session.drawing) : drawing()),
    review: () => review(list),
    results: () => finalReport(list),
    history: () => historyPage(main, demo ? examples : null),
    compare: () => compare(main, demo ? examples : null),
    models,
    settings: () => settings(main, demo),
    research: () => {
      main.innerHTML =
        heading(
          "Research & methodology",
          "NeuroTrace measures movement. Changes can reflect camera angle, practice or device differences.",
        ) +
        `<article><small>Research draft · Gaurav Chauhan · UPES</small><h2>What did the two tasks teach each other?</h2><p>We tested 27 model configurations using separate collections of tapping and spiral drawings. Shuffling the other task’s labels matched or exceeded the shared model in 20 of 39 tapping runs and all 39 spiral runs. These tests could not establish disease-specific transfer.</p><p>Changing the spiral guide also reduced the number of correctly classified controls from 10 of 15 to 5 of 15. These offline results cannot diagnose Parkinson’s disease.</p><div class="row"><a class="btn primary" href="https://github.com/gauravchauhan13/PD-detector/blob/main/research/NeuroTrace-IEEE-Paper.pdf" target="_blank" rel="noreferrer">Read paper (PDF)</a><a class="btn" href="https://github.com/gauravchauhan13/PD-detector/blob/main/research/NeuroTrace-Supplementary.pdf" target="_blank" rel="noreferrer">Supplement (PDF)</a></div></article><article><h2>01 / Tapping</h2><p>MediaPipe tracks 21 landmarks. We divide image-plane thumb–index distance by wrist-to-middle-knuckle length. A three-sample median suppresses spikes. A 0.14 palm reversal marks an opening. This estimate has no physical calibration. Quality gates require four openings, roughly 15 tracked frames/s, 85% visibility and no gap over 250 ms.</p><p>Hesitations exceed 1.5× the median interval. Pauses exceed 2×. These engineering thresholds have no clinical interpretation.</p></article><article><h2>02 / Drawing</h2><p>We measure pointer motion on a 500-unit square. Error uses the nearest of 601 reference samples. Event rate and stylus type affect velocity and acceleration. Static images lack these signals.</p></article><article><h2>03 / Evidence</h2><p>Subject-grouped splits isolate training, validation and testing. A zero motor score, including PD4T zero, does not identify a healthy control. Image labels are a separate target. Only hand tapping and drawing are assessed.</p>${link("models", "Inspect experiments")}</article>`;
    },
  };
  (pages[key] || home)();
  main.focus();
  window.scrollTo(0, 0);
}
$("theme").onclick = () =>
  localStorage.setItem(
    "nt.dark",
    document.documentElement.classList.toggle("dark"),
  );
document.documentElement.classList.toggle(
  "dark",
  localStorage.getItem("nt.dark") === "true",
);
$("skip").onclick = (e) => {
  e.preventDefault();
  main.focus();
};
window.onhashchange = render;
window.addEventListener("pagehide", () => cleanup());
document.addEventListener("click", (e) => {
  const a = e.target.closest("a");
  if (a?.hash === location.hash && a.hash !== "#content") {
    e.preventDefault();
    render();
  }
});
render();
