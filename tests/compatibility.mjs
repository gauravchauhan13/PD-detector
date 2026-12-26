// Synthetic geometry only. device and synthetic fields exercise production schema
// branches in memory. No submission, history writes, or model accuracy claims.
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { handFrame, pad } from "../dashboard/static/capture.mjs";
import { guide, taps, strokes } from "../dashboard/static/motion.mjs";
import {
  protocol,
  assess,
  combined,
  compatible,
} from "../dashboard/static/research.mjs";
const near = (x, y, tol = 1e-8) =>
  assert.ok(Math.abs(x - y) <= tol, `${x} vs ${y}`);
const records = [];
function record(kind, device, values) {
  const r = { protocol, kind, device, values, model: "none", synthetic: false };
  const a = assess(r);
  assert.equal(a.validity, "measured", a.issues.join(", "));
  assert.equal(a.prediction, null);
  assert.equal(a.uncertainty, null);
  assert.equal(a.decision, "inconclusive");
  records.push(r);
  return r;
}
// Synthetic palm measured relative to frame height. x and y are normalized
// separately, so ignoring aspect ratio would change the recovered aperture.
function frame(t, width, height, side, size = 0.22, light = 128) {
  const palm = size * height,
    sign = side === "Left" ? -1 : 1;
  const aperture = 0.55 - 0.4 * Math.cos(t * 4 * Math.PI);
  const lm = Array.from({ length: 21 }, () => ({ x: 0.5, y: 0.55 }));
  lm[0].y += size;
  lm[4].x -= (sign * aperture * palm) / (2 * width);
  lm[8].x += (sign * aperture * palm) / (2 * width);
  return handFrame({
    width,
    height,
    side,
    light,
    label: { categoryName: side, score: 0.98 },
    landmarks: [lm],
  });
}
for (const [w, h] of [
  [640, 480],
  [1280, 720],
  [1920, 1080],
  [480, 640],
]) {
  for (const size of [0.16, 0.32])
    for (const side of ["Left", "Right"]) {
      for (const rate of [15, 30, 60]) {
        const rows = Array.from({ length: 8 * rate + 1 }, (_, i) => {
          const t = i / rate;
          const r = frame(t, w, h, side, size);
          assert.equal(r.reason, "");
          near(r.d, 0.55 - 0.4 * Math.cos(4 * Math.PI * t));
          return { t, ...r };
        });
        const v = taps(rows);
        near(v["Duration (s)"], 8);
        near(v.FPS, rate);
        near(v["Peak frequency (Hz)"], 2);
        near(v["Frequency (Hz)"], 2, 0.04);
        assert.equal(v.Taps, 16);
        assert.deepEqual(v, taps(JSON.parse(JSON.stringify(rows))));
        if (size === 0.16 && w === 640)
          record(side, rate === 15 ? "video" : "webcam", v);
      }
    }
}
assert.match(frame(0, 640, 480, "Left", 0.13).reason, /closer/);
for (const light of [5, 248])
  assert.match(frame(0, 640, 480, "Right", 0.22, light).reason, /lighting/);
const rows = Array.from({ length: 241 }, (_, i) => ({
  t: i / 30,
  ...frame(i / 30, 640, 480, "Left"),
}));
assert.throws(() => taps(rows.slice(0, 201)));
assert.throws(() => taps(rows.filter((_, i) => i < 100 || i > 109)));
assert.throws(() =>
  taps(rows.map((r, i) => (i % 4 === 0 ? { ...r, d: null } : r))),
);
assert.throws(() =>
  taps(rows.map((r, i) => (i === 33 ? { ...r, t: r.t - 0.1 } : r))),
);
assert.throws(() =>
  taps(rows.map((r, i) => (i === 65 ? { ...r, wrist: [0, 0, 90] } : r))),
);
// Canvas spy exercises the actual pointer handlers and renderer, including
// their 500-unit logical coordinates and timestamps in seconds.
function draw(kind, device, size, hz, pressure) {
  let result;
  const widths = new Map();
  const ctx = {
    clearRect(x, y, w, h) {
      assert.deepEqual([x, y, w, h], [0, 0, 500, 500]);
    },
    beginPath() {},
    moveTo() {},
    lineTo() {},
    stroke() {
      widths.set(this.lineWidth, this.strokeStyle);
    },
  };
  const canvas = {
    getContext: () => ctx,
    getBoundingClientRect: () => ({
      left: 19,
      top: 37,
      width: size,
      height: size,
    }),
    setPointerCapture() {},
  };
  const ui = {
    kind: { value: kind },
    pad: canvas,
    clear: {},
    analyze: {},
    notice: {},
  };
  globalThis.document = { getElementById: (id) => ui[id] };
  try {
    pad((k, r, d) => {
      assert.equal(d, device);
      assert.equal(k, kind);
      result = r;
    });
    const ref = guide(kind);
    assert.equal(ref.length, 601);
    for (let j = 0; j <= 600; j += 5) {
      const { x, y } = ref[j];
      if (kind === "Spiral") {
        near(Math.hypot(x - 250, y - 250), j / 3);
        near(x, 250 + (j / 3) * Math.cos((j * Math.PI) / 100));
        near(y, 250 + (j / 3) * Math.sin((j * Math.PI) / 100));
      } else {
        near(x, 40 + (420 * j) / 600);
        near(y, 250 + 100 * Math.sin((j * Math.PI) / 100));
      }
      const e = {
        isPrimary: true,
        pointerId: 1,
        pointerType: device,
        timeStamp: 1250 + (j * 200) / hz,
        clientX: 19 + (size * x) / 500,
        clientY: 37 + (size * y) / 500,
        pressure: pressure(j),
      };
      if (j === 0) canvas.onpointerdown(e);
      else canvas.onpointermove(e);
    }
    canvas.onpointerup();
    ui.analyze.onclick();
    assert.ok(result, ui.notice.textContent);
    assert.equal(widths.get(10), "#879ebc55");
    assert.equal(widths.get(4), "#0da99b");
    near(result.metrics["Duration (s)"], 120 / hz);
    near(result.metrics["Event rate (Hz)"], hz);
    near(result.metrics["RMS error (px)"], 0);
    near(result.metrics["Guide coverage (%)"], 100);
    assert.deepEqual(strokes(result.path, kind).speed, result.speed);
    return record(kind, device, result.metrics);
  } finally {
    delete globalThis.document;
  }
}
for (const kind of ["Spiral", "Wave"]) {
  const mouse = draw(kind, "mouse", 240, 30, () => 0.7);
  const touch = draw(kind, "touch", 500, 60, () => 0.3);
  const pen = draw(kind, "pen", 800, 120, (i) => 0.3 + i / 1500);
  const fallback = draw(kind, "pen", 500, 60, () => 0.5);
  for (const d of [mouse, touch, fallback])
    assert.ok(!("Pressure" in d.values));
  near(pen.values.Pressure, 0.5);
  near(mouse.values["Length (px)"], pen.values["Length (px)"]);
  near(mouse.values["Speed (px/s)"] * 2, touch.values["Speed (px/s)"]);
  assert.ok(!compatible(mouse, touch));
  assert.equal(assess({ ...mouse, values: pen.values }).validity, "invalid");
  assert.throws(() =>
    strokes(
      guide(kind)
        .slice(0, 180)
        .map((p, i) => ({ ...p, t: i / 30 })),
      kind,
    ),
  );
}
const registry = JSON.parse(
  readFileSync(new URL("../dashboard/registry.json", import.meta.url), "utf8"),
);
const candidates = registry.filter((r) =>
  ["tap", "sst", "dst"].includes(r.task),
);
assert.ok(candidates.length >= 14);
for (const m of candidates) {
  assert.equal(m.status, "offline only");
  assert.match(m.compatibility, /no browser parity/i);
  const hand = m.task === "tap";
  assert.equal(m.dataset, hand ? "ROC-HCI" : "UCI 395");
  if (m.variant === "trajectory") assert.match(m.input, /RSS and pressure/);
  if (hand) assert.match(m.input, /angle/i);
  if (["hybrid", "raster"].includes(m.variant)) assert.match(m.input, /224/);
  for (const r of records) {
    assert.equal(assess({ ...r, model: m.id }).validity, "invalid");
    assert.equal(assess({ ...r, model: m.id }).prediction, null);
  }
}
assert.match(combined([records[0]]).fusion.reason, /missing/);
const both = combined([records[0], records.at(-1)]);
assert.notEqual(both.tasks[0].target, both.tasks[1].target);
assert.equal(both.fusion.prediction, null);
if (process.argv.includes("--json")) console.log(JSON.stringify(records));
else
  console.log(
    `PASS 48 camera geometries/rates, 8 drawing cases, ${candidates.length} offline model exclusions.`,
  );
