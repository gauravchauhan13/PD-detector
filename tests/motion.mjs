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
