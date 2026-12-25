import { taps, guide, strokes } from "./motion.mjs";
const $ = (id) => document.getElementById(id);
export function plot(canvas, rows, end = Infinity) {
  const c = canvas.getContext("2d"),
    w = canvas.width,
    h = canvas.height;
  c.clearRect(0, 0, w, h);
  c.strokeStyle = "#8ba9bc40";
  c.lineWidth = 1;
  for (let y = 0; y < h; y += h / 5) {
    c.beginPath();
    c.moveTo(0, y);
    c.lineTo(w, y);
    c.stroke();
  }
  const peak = Math.max(0.01, ...rows.map((r) => r.d || 0)),
    duration = Math.max(0.01, rows.at(-1)?.t || 0);
  c.beginPath();
  c.lineWidth = 3;
  c.strokeStyle = "#14b8a6";
  let gap = true;
  for (const { t, d } of rows) {
    if (t > end) break;
    if (d == null) {
      gap = true;
      continue;
    }
    c[gap ? "moveTo" : "lineTo"](
      (t * w) / duration,
      h - 7 - (d * (h - 14)) / peak,
    );
    gap = false;
  }
  c.stroke();
}
export function skeleton(canvas, hand) {
  const c = canvas.getContext("2d"),
    w = canvas.width,
    h = canvas.height;
  c.clearRect(0, 0, w, h);
  if (!hand) return;
  for (const chain of [
    [0, 1, 2, 3, 4],
    [0, 5, 6, 7, 8],
    [5, 9, 10, 11, 12],
    [9, 13, 14, 15, 16],
    [13, 17, 18, 19, 20],
    [17, 0],
    [4, 8],
  ]) {
    c.beginPath();
    c.strokeStyle = chain[0] === 4 ? "#ffa867" : "#44ddc4";
    c.lineWidth = 4;
    for (const i of chain) c.lineTo(hand[i][0] * w, hand[i][1] * h);
    c.stroke();
  }
  for (const [x, y] of hand) {
    c.beginPath();
    c.arc(x * w, y * h, 5, 0, 7);
    c.fillStyle = "#edfffc";
    c.fill();
  }
}
export function trace(canvas, points, kind, heat = false, end = Infinity) {
  const c = canvas.getContext("2d");
  c.clearRect(0, 0, 500, 500);
  c.lineCap = "round";
  function draw(path, width, color) {
    c.lineWidth = width;
    path.forEach(({ x, y, t, err, start }, i) => {
      if (!i || start || t > end) return;
      c.beginPath();
      c.moveTo(path[i - 1].x, path[i - 1].y);
      c.lineTo(x, y);
      c.strokeStyle =
        color || "hsl(" + Math.max(5, 174 - err * 6) + " 76% 45%)";
      c.stroke();
    });
  }
  draw(guide(kind), 10, "#879ebc55");
  draw(points, 4, heat ? null : "#0da99b");
}
export function pad(done) {
  const canvas = $("pad");
  let points = [],
    id,
    origin;
  function clear() {
    points = [];
    id = null;
    trace(canvas, [], $("kind").value);
  }
  clear();
  $("clear").onclick = $("kind").onchange = clear;
  function add(e, start = false) {
    const box = canvas.getBoundingClientRect(),
      t = (e.timeStamp - origin) / 1000;
    if (t <= points.at(-1)?.t || points.length >= 10000) return;
    const x = (500 * (e.clientX - box.left)) / box.width,
      y = (500 * (e.clientY - box.top)) / box.height;
    if (Math.min(x, y) < 0 || Math.max(x, y) > 500) {
      id = null;
      return;
    }
    points.push({
      x,
      y,
      t,
      start,
      p: e.pointerType === "pen" ? e.pressure : null,
    });
    trace(canvas, points, $("kind").value);
  }
  canvas.onpointerdown = (e) => {
    if (!e.isPrimary) return;
    if (!points.length) origin = e.timeStamp;
    id = e.pointerId;
    canvas.setPointerCapture(id);
    add(e, true);
  };
  canvas.onpointermove = (e) => {
    if (e.pointerId === id) add(e);
  };
  canvas.onpointerup = canvas.onpointercancel = () => (id = null);
  $("analyze").onclick = () => {
    try {
      const kind = $("kind").value;
      done(kind, strokes(points, kind));
    } catch (e) {
      $("notice").textContent = e.message;
    }
  };
}
export function camera(done) {
  let watchdog,
    active = true,
    model,
    stableSince,
    rows = [],
    start,
    stream,
    url,
    previous = -1,
    last,
    side;
  const v = $("feed"),
    canvas = $("overlay"),
    msg = $("notice"),
    run = $("record");
  const tiny = document
    .createElement("canvas")
    .getContext("2d", { willReadFrequently: true });
  tiny.canvas.width = tiny.canvas.height = 16;
  function stop() {
    clearTimeout(watchdog);
    active = false;
    stream?.getTracks().forEach((t) => t.stop());
    v.pause();
    model?.close();
    if (url) URL.revokeObjectURL(url);
  }
  function fail(e) {
    stop();
    msg.textContent = e.message;
    $("retry").hidden = false;
  }
  function frame(now, metadata) {
    if (!active) return;
    try {
      const time = metadata.mediaTime;
      if (time !== previous && v.readyState >= 2) {
        clearTimeout(watchdog);
        watchdog = setTimeout(() => {
          if (active) fail(Error("Video interrupted"));
        }, 1800);
        const fps = 1 / (time - previous);
        previous = time;
        const res = model.detectForVideo(v, performance.now()),
          lm = res.landmarks[0],
          label = (res.handedness ?? res.handednesses)?.[0]?.[0];
        // Tasks Vision browser labels were checked on unmirrored bilateral clips.
        // Mirrored sources can still require an explicit hand selection.
        const name = label?.categoryName ?? null;
        const hand = lm?.map((p) => [p.x, p.y]);
        skeleton(canvas, hand);
        tiny.drawImage(v, 0, 0, 16, 16);
        const light =
          tiny
            .getImageData(0, 0, 16, 16)
            .data.filter((_, i) => i % 4 === 1)
            .reduce((x, y) => x + y, 0) / 256;
        const dist = (i, j) =>
          Math.hypot(
            (lm[i].x - lm[j].x) * v.videoWidth,
            (lm[i].y - lm[j].y) * v.videoHeight,
          );
        const palm = lm && dist(0, 9);
        const reason =
          light < 38 || light > 240
            ? "Adjust lighting"
            : !lm
              ? "Show one hand"
              : palm < v.videoHeight * 0.15
                ? "Move closer"
                : hand.flat().some((x) => x < 0.02 || x > 0.98)
                  ? "Center your entire hand"
                  : !label || label.score < 0.65
                    ? "Keep palm facing camera"
                    : side && name !== side
                      ? "Use the same hand"
                      : "";
        if (url && start == null) {
          if (reason || last !== name) stableSince = undefined;
          if (!reason) {
            stableSince ??= time;
            if (time - stableSince >= 0.35) {
              side = name;
              start = time;
            }
          }
        }
        if (!reason) last = name;
        run.disabled = !!url || !!reason || start != null;
        const t = time - start;
        if (start != null && t >= 0) {
          if (t > 8.25 && (!rows.length || t - rows.at(-1).t > 0.25))
            throw Error("Recording interrupted");
          rows.push({
            t,
            d: reason ? null : dist(4, 8) / palm,
            hand: reason ? null : hand,
          });
          plot($("signal"), rows);
          if (t >= 8) {
            if (
              rows[0].t > 0.25 ||
              8 - (rows.findLast((r) => r.hand)?.t ?? 0) > 0.25 ||
              rows.find((r) => r.hand)?.t > 0.25
            )
              throw Error("Tracking lost at boundary");
            const metrics = taps(rows);
            stop();
            done($("side").value || side, metrics, rows);
            return;
          }
        }
        msg.textContent = [
          reason || "Detected " + name,
          Math.round(fps) + " fps",
          "Light " + Math.round(light),
          label ? "Handedness " + Math.round(label.score * 100) + "%" : "",
          start == null
            ? url
              ? "Waiting for stable tracking"
              : "Ready check"
            : t < 0
              ? "Begin in " + Math.ceil(-t)
              : Math.ceil(8 - t) +
                "s left • " +
                taps(rows, true) +
                " taps • " +
                Math.round(
                  (100 * rows.filter((r) => r.hand).length) / rows.length,
                ) +
                "% visible",
        ]
          .filter(Boolean)
          .join("  /  ");
      }
      v.requestVideoFrameCallback(frame);
    } catch (e) {
      fail(e);
    }
  }
  run.onclick = () => {
    side = last;
    $("side").disabled = true;
    start = previous + (url ? 0 : 3);
    run.disabled = true;
  };
  async function init(file) {
    $("enable").disabled = $("clip").disabled = true;
    msg.textContent = "Loading MediaPipe…";
    try {
      const base =
        "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14";
      const { HandLandmarker, FilesetResolver } = await import(base);
      model = await HandLandmarker.createFromOptions(
        await FilesetResolver.forVisionTasks(base + "/wasm"),
        {
          baseOptions: {
            modelAssetPath:
              "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task",
          },
          runningMode: "VIDEO",
          numHands: 1,
        },
      );
      if (!active) return stop();
      if (file) {
        $("side").disabled = true;
        v.src = url = URL.createObjectURL(file);
        v.playbackRate = 0.4;
      } else
        v.srcObject = stream = await navigator.mediaDevices.getUserMedia({
          video: {
            width: { ideal: 640 },
            height: { ideal: 480 },
            frameRate: { ideal: 30 },
          },
        });
      if (!active) return stop();
      v.onended = () => {
        if (active) fail(Error("Capture stopped early"));
      };
      if (stream) stream.getVideoTracks()[0].onended = v.onended;
      await v.play();
      canvas.width = v.videoWidth;
      canvas.height = v.videoHeight;

      if (!v.requestVideoFrameCallback)
        throw Error("Use a browser supporting video frame timestamps");
      v.requestVideoFrameCallback(frame);
    } catch (e) {
      if (active) fail(e);
    }
  }
  $("enable").onclick = () => init();
  $("clip").onchange = (e) => {
    if (e.target.files[0]) init(e.target.files[0]);
  };
  return stop;
}
