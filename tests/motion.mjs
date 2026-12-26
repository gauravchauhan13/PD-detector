import assert from "node:assert/strict";
import { taps, sample, strokes, guide } from "../dashboard/static/motion.mjs";
for (const rate of [1, 2, 3]) {
  const rows = sample(rate);
  for (const stride of [1, 2]) {
    const x = taps(
      rows
        .filter((_, i) => i % stride === 0)
        .map((r, i) => ({
          ...r,
          d: r.d + 0.02 * Math.sin(i),
          t: r.t + 0.002 * Math.sin(i),
        })),
    );
    assert.ok(Math.abs(x["Frequency (Hz)"] - rate) < 0.06);
  }
}
assert.throws(() => taps(sample().slice(20, 80)));
assert.throws(() => taps(sample().filter((r) => r.t < 2 || r.t > 3)));
assert.throws(() => taps(sample().map((r) => ({ ...r, d: 0.1 }))));
assert.throws(() => strokes([], "Wave"));
for (const kind of ["Spiral", "Line", "Wave"])
  assert.equal(
    strokes(
      guide(kind).map((r, i) => ({ ...r, t: i / 60 })),
      kind,
    ).metrics["Deviation (px)"],
    0,
  );
const now = performance.now();
for (let i = 0; i < 1000; i++) taps(sample());
console.log(
  "1000 generated 8s traces + extraction (ms)",
  performance.now() - now,
);
const steady = taps(sample());
assert.equal(steady.Taps, 16);
assert.equal(steady["Interval (ms)"], 500);
assert.ok(steady["Rhythm CV (%)"] < 1e-9);
assert.ok(steady["Decrement (%)"] > 0);
const paused = taps(
  sample().map((r) => (r.t > 3 && r.t < 4.5 ? { ...r, d: 0.12 } : r)),
);
assert.equal(paused.Pauses, 1);
assert.throws(() =>
  taps(sample().map((r, i) => (i % 5 === 0 ? { ...r, d: null } : r))),
);
assert.throws(() =>
  taps(sample().map((r, i) => (i === 10 ? { ...r, t: NaN } : r))),
);
const line = Array.from({ length: 21 }, (_, i) => ({
  x: 10 * i,
  y: 10,
  t: i * 0.1,
  p: 0.6,
  start: i % 11 === 0,
}));
const pen = strokes(line, "Freehand").metrics;
assert.equal(pen.Interruptions, 1);
assert.ok(Math.abs(pen.Pressure - 0.6) < 1e-6);
assert.ok(Math.abs(pen["Speed (px/s)"] - 100) < 1e-6);
assert.ok(!("Deviation (px)" in pen));
assert.throws(() => strokes([...line, { x: 1, y: 2, t: -1 }], "Line"));
import { handFrame, pad, checkClip } from "../dashboard/static/capture.mjs";
const input = {
  landmarks: [sample()[5].hand.map(([x, y]) => ({ x, y }))],
  label: { categoryName: "Right", score: 0.98 },
  width: 640,
  height: 480,
  light: 118,
  side: "Right",
};
await assert.rejects(
  checkClip(new Blob(["not really a video"], { type: "video/mp4" })),
  /header/,
);
await assert.rejects(
  checkClip(new Blob(["invalid content"], { type: "text/html" })),
  /MP4/,
);
await assert.rejects(checkClip({ type: "video/webm", size: 101e6 }), /100 MB/);
const good = handFrame(input);
assert.equal(good.reason, "");
for (const invalid of [
  { light: 12 },
  { light: 244 },
  { side: "Left" },
  { landmarks: [] },
  { landmarks: [[]] },
  { landmarks: [...input.landmarks, ...input.landmarks] },
  { label: { categoryName: "Right", score: 0.3 } },
]) {
  assert.ok(handFrame({ ...input, ...invalid }).reason);
}
const mirror = handFrame({
  ...input,
  landmarks: [input.landmarks[0].map(({ x, y }) => ({ x: 1 - x, y }))],
});
assert.ok(Math.abs(mirror.d - good.d) < 1e-9);
assert.throws(
  () =>
    taps(
      sample().map((r, i) => ({
        ...r,
        wrist: [i === 100 ? 190 : 50, 20, 100],
      })),
    ),
  /camera/,
);
assert.throws(() =>
  taps(sample().map((r, i) => (i === 5 ? { ...r, d: -5 } : r))),
);
assert.throws(() =>
  taps(sample().map((r, i) => (i === 5 ? { ...r, t: 0, d: null } : r))),
);
assert.ok(steady["Speed decrement (%)"] > 0);
assert.ok(steady["Onset delay (ms)"] > 0);
assert.equal(steady["Peak frequency (Hz)"], 2);
assert.ok(steady["Normalized jerk"] > 0);
assert.ok(Object.values(steady).every(Number.isFinite));
assert.ok(Object.keys(steady).every((k) => k.length <= 40));
const partial = guide("Spiral")
  .slice(0, 230)
  .map((r, i) => ({ ...r, t: i / 60 }));
assert.throws(() => strokes(partial, "Spiral"), /entire guide/);
const complete = guide("Spiral").map((r, i) => ({
  ...r,
  t: i / 60,
  p: 0.5,
  start: i === 300,
}));
const sketch = strokes(complete, "Spiral");
assert.equal(sketch.metrics["Guide coverage (%)"], 100);
assert.equal(sketch.segments.length, 2);
assert.equal(sketch.segments[1].rmsError, 0);
assert.ok(!("Pressure" in sketch.metrics));
assert.throws(() =>
  strokes(
    complete.map((r) => ({ ...r, p: 1.1 })),
    "Spiral",
  ),
);
assert.throws(() => strokes(line, "Unspecified"));
assert.throws(() =>
  strokes(
    line.map((r, i) => (i === 11 ? { ...r, t: 0 } : r)),
    "Freehand",
  ),
);
const elem = {
  kind: { value: "Wave" },
  clear: {},
  analyze: {},
  notice: {},
  pad: {
    getContext: () => ({
      clearRect() {},
      beginPath() {},
      moveTo() {},
      lineTo() {},
      stroke() {},
    }),
  },
};
globalThis.document = { getElementById: (id) => elem[id] };
pad(() => assert.fail("Unexpected drawing completion"));
elem.pad.onpointerdown({ isPrimary: true, pointerType: "other" });
elem.analyze.onclick();
assert.match(elem.notice.textContent, /mouse, pen or touchscreen/);
delete globalThis.document;
console.log(
  "Frame validity, mirroring, signal features, stroke coverage and device tests passed.",
);
