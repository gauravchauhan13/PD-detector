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
    origin,
    device,
    invalid;
  function clear() {
    points = [];
    device = invalid = undefined;
    $("notice").textContent = "";
    id = null;
    trace(canvas, [], $("kind").value);
  }
  clear();
  $("clear").onclick = $("kind").onchange = clear;
  function add(e, start = false) {
    const box = canvas.getBoundingClientRect(),
      t = (e.timeStamp - origin) / 1000;
    if (points.length >= 10000 || (start && t <= points.at(-1)?.t)) {
      invalid = "Too many or overlapping events. Clear and retry.";
      $("notice").textContent = invalid;
      id = null;
      return;
    }
    if (t <= points.at(-1)?.t) return;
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
    if (!e.isPrimary || invalid) return;
    if (
      !["mouse", "pen", "touch"].includes(e.pointerType) ||
      (device && device !== e.pointerType)
    ) {
      invalid = "Use one mouse, pen or touchscreen. Clear and retry.";
      $("notice").textContent = invalid;
      return;
    }
    device = e.pointerType;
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
      if (invalid) throw Error(invalid);
      done(kind, strokes(points, kind), device);
    } catch (e) {
      $("notice").textContent = "Invalid drawing. " + e.message;
    }
  };
}
export function handFrame({ landmarks, label, width, height, light, side }) {
  const lm = landmarks?.[0],
    name = label?.categoryName;
  if (!Number.isFinite(light) || light < 38 || light > 240)
    return { reason: "Adjust lighting" };
  if (landmarks?.length !== 1 || lm?.length !== 21)
    return { reason: "Show one hand" };
  if (
    ![width, height].every((v) => Number.isFinite(v) && v > 0) ||
    lm.some(
      (p) =>
        ![p?.x, p?.y].every(
          (v) => Number.isFinite(v) && v >= 0.02 && v <= 0.98,
        ),
    )
  )
    return { reason: "Center your entire hand" };
  const dist = (i, j) =>
    Math.hypot((lm[i].x - lm[j].x) * width, (lm[i].y - lm[j].y) * height);
  const palm = dist(0, 9);
  if (palm < height * 0.15) return { reason: "Move closer" };
  if (
    !["Left", "Right"].includes(name) ||
    !Number.isFinite(label.score) ||
    label.score > 1 ||
    label.score < 0.65
  )
    return { reason: "Keep palm facing camera" };
  if (side && name !== side) return { reason: "Use the same hand" };
  return {
    reason: "",
    d: dist(4, 8) / palm,
    wrist: [lm[0].x * width, lm[0].y * height, palm],
  };
}

export async function checkClip(file) {
  if (
    !/^video\/(mp4|webm|quicktime)$/.test(file.type) ||
    file.size < 12 ||
    file.size > 100e6
  )
    throw Error("Choose an MP4, MOV or WebM video up to 100 MB.");
  const bytes = new Uint8Array(await file.slice(0, 12).arrayBuffer());
  const valid =
    file.type === "video/webm"
      ? [0x1a, 0x45, 0xdf, 0xa3].every((b, i) => b === bytes[i])
      : String.fromCharCode(...bytes.slice(4, 8)) === "ftyp";
  if (!valid) throw Error("File header does not match the video format.");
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
    model = undefined;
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
        const { reason, d, wrist } = handFrame({
          landmarks: res.landmarks,
          label,
          width: v.videoWidth,
          height: v.videoHeight,
          light,
          side,
        });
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
            d: reason ? null : d,
            wrist,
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
            const selected = $("side").value || side;
            metrics["Side override"] = Number(selected !== side);
            done(selected, metrics, rows, url ? "video" : "webcam");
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
    watchdog = setTimeout(() => {
      if (active)
        fail(
          Error(
            "Camera setup timed out. Check permission and network, then retry.",
          ),
        );
    }, 45000);
    try {
      if (file) await checkClip(file);
      if (!active) return;
      const base =
        "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14";
      const { HandLandmarker, FilesetResolver } = await import(base);
      if (!active) return;
      if (!file && !navigator.mediaDevices?.getUserMedia)
        throw Error("Camera unavailable. Use HTTPS or a local clip.");
      model = await HandLandmarker.createFromOptions(
        await FilesetResolver.forVisionTasks(base + "/wasm"),
        {
          baseOptions: {
            modelAssetPath:
              "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task",
          },
          runningMode: "VIDEO",
          numHands: 2,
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
      v.onerror = () => {
        if (active) fail(Error("Cannot decode video. Check the recording."));
      };
      v.onended = () => {
        if (active) fail(Error("Capture stopped early"));
      };
      if (stream) stream.getVideoTracks()[0].onended = v.onended;
      await v.play();
      if (!active) return;
      if (
        file &&
        (!Number.isFinite(v.duration) ||
          v.duration < 8.35 ||
          v.videoWidth * v.videoHeight > 4096 * 2160)
      )
        throw Error("Choose a clip at least 9 seconds long, up to 4K.");
      canvas.width = v.videoWidth;
      canvas.height = v.videoHeight;

      if (!v.requestVideoFrameCallback)
        throw Error("Use a browser supporting video frame timestamps");
      clearTimeout(watchdog);
      watchdog = setTimeout(() => {
        if (active)
          fail(Error("No video frames received. Check your camera or clip."));
      }, 5000);
      v.requestVideoFrameCallback(frame);
    } catch (e) {
      if (active)
        fail(
          e.name === "NotAllowedError"
            ? Error(
                "Camera permission denied. Allow camera access or choose a local clip.",
              )
            : e.name === "NotFoundError"
              ? Error("No camera found. Connect one or choose a local clip.")
              : e,
        );
    }
  }
  $("enable").onclick = () => init();
  $("clip").onchange = (e) => {
    if (e.target.files[0]) init(e.target.files[0]);
  };
  return stop;
}
