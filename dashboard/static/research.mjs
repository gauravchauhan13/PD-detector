// Pure measurement contract shared by the browser and deterministic tests.
export const protocol = "nt-motion-2";
const hand = (r) => ["Left", "Right"].includes(r.kind);
export function compatible(a, b, bilateral = false) {
  return (
    (a.kind === b.kind || (bilateral && hand(a) && hand(b))) &&
    a.protocol === protocol &&
    b.protocol === protocol &&
    a.device &&
    a.device !== "unknown" &&
    a.device === b.device &&
    a.model === b.model &&
    a.synthetic === b.synthetic
  );
}
export function assess(r) {
  const tap = hand(r),
    v = r.values ?? {},
    device = r.device;
  const issues = [];
  const required = tap
    ? [
        "Frequency (Hz)",
        "Amplitude (palms)",
        "Taps",
        "Visible (%)",
        "FPS",
        "Duration (s)",
        "Max gap (ms)",
      ]
    : [
        "Length (px)",
        "Speed (px/s)",
        "Duration (s)",
        ...(r.kind === "Freehand" ? [] : ["Guide coverage (%)"]),
      ];
  if (![...required, ...Object.keys(v)].every((k) => Number.isFinite(v[k])))
    issues.push("Missing or invalid measurement");
  if (
    r.protocol !== protocol ||
    r.model !== "none" ||
    !(tap || ["Spiral", "Line", "Wave", "Freehand"].includes(r.kind))
  )
    issues.push("Unsupported protocol");
  if (
    !(r.synthetic
      ? device === "synthetic"
      : (tap ? ["webcam", "video"] : ["mouse", "touch", "pen"]).includes(
          device,
        ))
  )
    issues.push("Unsupported device");
  if (
    tap &&
    (v.Taps < 4 ||
      v.FPS < 14.95 ||
      v["Visible (%)"] < 85 ||
      v["Visible (%)"] > 100 ||
      v["Duration (s)"] < 7.5 ||
      v["Duration (s)"] > 8.25 ||
      v["Max gap (ms)"] <= 0 ||
      v["Max gap (ms)"] > 250.001 ||
      v["Frequency (Hz)"] <= 0 ||
      v["Amplitude (palms)"] <= 0)
  )
    issues.push("Incomplete or unstable recording");
  if (
    !tap &&
    ((r.kind !== "Freehand" &&
      !(v["Guide coverage (%)"] >= 65 && v["Guide coverage (%)"] <= 100)) ||
      ("Pressure" in v &&
        (device !== "pen" || !(v.Pressure > 0 && v.Pressure <= 1))) ||
      v["Length (px)"] < 50 ||
      v["Speed (px/s)"] <= 0 ||
      v["Duration (s)"] <= 0)
  )
    issues.push("Incomplete stroke");
  const quality = tap
    ? { visibility: v["Visible (%)"], fps: v.FPS, gap_ms: v["Max gap (ms)"] }
    : {
        coverage: v["Guide coverage (%)"] ?? null,
        pressure_available: Number.isFinite(v.Pressure),
      };
  return {
    modality: tap ? "tapping" : "drawing",
    kind: r.kind,
    protocol: r.protocol,
    device,
    synthetic: r.synthetic,
    biomarkers: v,
    quality,
    issues,
    validity: issues.length ? "invalid" : "measured",
    target: tap ? "expert hand rating 0-4" : "tablet PD/control class",
    prediction: null,
    uncertainty: null,
    model: null,
    preprocessing: protocol,
    decision: "inconclusive",
    limitation: tap
      ? "Palm distance cannot replace the source angle features."
      : "Browser traces differ from the training tablet protocol.",
  };
}
export function combined(rows) {
  const tasks = rows.map(assess);
  return {
    schema: 2,
    tasks,
    fusion: {
      status: "experimental-disabled",
      prediction: null,
      reason: tasks.some((r) => r.validity === "invalid")
        ? "invalid input"
        : new Set(tasks.map((r) => r.modality)).size < 2
          ? "missing modality"
          : "incompatible targets and no validated pairs",
    },
  };
}
const mean = (a) => a.reduce((s, x) => s + x, 0) / a.length;
const median = (a) => {
  let b = [...a].sort((x, y) => x - y);
  return (b[Math.floor((a.length - 1) / 2)] + b[Math.floor(a.length / 2)]) / 2;
};
export function trend(values) {
  if (!values.length || !values.every(Number.isFinite))
    throw Error("Invalid series");
  const n = values.length,
    history = values.slice(0, -1),
    baseline = mean(values.slice(0, Math.min(3, Math.max(1, n - 1)))),
    avg = mean(values);
  const sd =
    n > 1
      ? Math.sqrt(values.reduce((s, x) => s + (x - avg) ** 2, 0) / (n - 1))
      : null;
  const center = n >= 6 ? median(history) : null;
  const mad = n >= 6 ? median(history.map((x) => Math.abs(x - center))) : null;
  return {
    n,
    baseline,
    change: n > 1 ? values.at(-1) - baseline : null,
    rolling: mean(values.slice(-3)),
    sd,
    flag: mad > 0 ? Math.abs(values.at(-1) - center) > 3 * 1.4826 * mad : null,
  };
}
// Inspect bytes before decoding. Limit dimensions even for highly compressed files.
export async function imageHeader(file) {
  if (!file || file.size > 5e6) throw Error("size");
  const a = new DataView(await file.arrayBuffer());
  let w = 0,
    h = 0;
  if (
    file.type === "image/png" &&
    a.getUint32(0) === 0x89504e47 &&
    a.getUint32(4) === 0x0d0a1a0a &&
    a.getUint32(12) === 0x49484452
  ) {
    w = a.getUint32(16);
    h = a.getUint32(20);
  }
  if (file.type === "image/jpeg" && a.getUint16(0) === 0xffd8) {
    for (let i = 2; i + 9 < a.byteLength; ) {
      if (a.getUint8(i++) !== 255) break;
      const marker = a.getUint8(i++),
        len = a.getUint16(i);
      if ([192, 193, 194].includes(marker)) {
        h = a.getUint16(i + 3);
        w = a.getUint16(i + 5);
        break;
      }
      if (len < 2 || marker === 218) break;
      i += len;
    }
  }
  if (!w || !h || w * h > 16000000 || Math.max(w, h) > 8192)
    throw Error("dimensions");
  return { w, h };
}
