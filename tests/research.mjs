import assert from "node:assert/strict";
import { sample, taps, strokes, guide } from "../dashboard/static/motion.mjs";
import {
  combined,
  compatible,
  trend,
  assess,
  imageHeader,
  protocol,
} from "../dashboard/static/research.mjs";
const a = {
  kind: "Right",
  model: "none",
  device: "webcam",
  synthetic: false,
  protocol,
  values: taps(sample()),
};
const d = {
  ...a,
  kind: "Spiral",
  device: "mouse",
  values: strokes(
    guide("Spiral").map((p, i) => ({ ...p, t: i / 50 })),
    "Spiral",
  ).metrics,
};
assert.equal(assess(a).validity, "measured");
assert.equal(assess(d).validity, "measured");
assert.equal(assess({ ...a, values: {} }).validity, "invalid");
assert.equal(assess({ ...a, device: "unknown" }).validity, "invalid");
assert.equal(combined([a]).fusion.reason, "missing modality");
assert.equal(combined([a, d]).fusion.prediction, null);
assert.ok(!compatible(a, { ...a, device: "video" }));
assert.ok(!compatible(a, { ...a, protocol: "legacy" }));
assert.ok(!compatible(a, { ...a, model: "other" }));
assert.ok(compatible(a, { ...a, kind: "Left" }, true));
assert.equal(trend([1, 2, 3, 2, 3, 30]).flag, true);
assert.equal(trend([1, 2, 3]).rolling, 2);
await assert.rejects(imageHeader(new Blob(["bad"], { type: "image/jpeg" })));
console.log("Assessment and comparison contracts passed");
