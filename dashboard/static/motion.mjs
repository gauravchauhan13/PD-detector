const mean = (a) => a.reduce((x, y) => x + y, 0) / a.length;
const cv = (a) =>
  (100 * Math.sqrt(mean(a.map((x) => (x - mean(a)) ** 2)))) / mean(a);
const diff = (a) => a.slice(1).map((x, i) => x - a[i]);
export function taps(rows, live = false) {
  const valid = rows.filter((r) => Number.isFinite(r.d));
  const times = valid.map((r) => r.t),
    gaps = diff(times),
    seconds = times.at(-1) - times[0];
  const fps = (valid.length - 1) / seconds,
    visibility = (100 * valid.length) / rows.length;
  if (
    !live &&
    (valid.length < 45 ||
      !Number.isFinite(seconds) ||
      seconds < 7.5 ||
      fps < 14.95 ||
      visibility < 85 ||
      gaps.some((x) => !Number.isFinite(x) || x <= 0 || x > 0.25))
  )
    throw Error(
      "Interrupted capture. Improve lighting, keep the full hand visible and retry at 15 fps or higher.",
    );
  const smooth = valid.map(
    ({ d }, i) =>
      [valid[i - 1]?.d ?? d, d, valid[i + 1]?.d ?? d].sort((a, b) => a - b)[1],
  );
  let low = 0,
    high = 0,
    up = false;
  const events = [];
  for (let i = 1; i < smooth.length; i++) {
    if (!up) {
      if (smooth[i] < smooth[low]) low = i;
      if (smooth[i] - smooth[low] > 0.14) {
        high = i;
        up = true;
      }
    } else {
      if (smooth[i] > smooth[high]) high = i;
      if (smooth[high] - smooth[i] > 0.14) {
        if (times[high] - (events.at(-1)?.t ?? -1) > 0.145)
          events.push({
            t: times[high],
            amp: smooth[high] - smooth[low],
            open: (smooth[high] - smooth[low]) / (times[high] - times[low]),
            peak: high,
          });
        low = i;
        up = false;
      }
    }
  }
  if (live) return events.length;
  if (events.length < 4)
    throw Error(
      "Fewer than four clear cycles. Retry with distinct opening and closing movements.",
    );
  const intervals = diff(events.map((e) => e.t)),
    amps = events.map((e) => e.amp);
  const closing = events.slice(0, -1).map(({ peak, t }, i) => {
    let end = peak + 1;
    for (let j = end; j < events[i + 1].peak; j++)
      if (smooth[j] < smooth[end]) end = j;
    return (smooth[peak] - smooth[end]) / (times[end] - t);
  });
  const typical = [...intervals].sort((a, b) => a - b)[
    Math.floor(intervals.length / 2)
  ];
  return {
    Taps: events.length,
    "Frequency (Hz)": 1 / mean(intervals),
    "Interval (ms)": 1000 * mean(intervals),
    "Rhythm CV (%)": cv(intervals),
    "Amplitude (palms)": mean(amps),
    "Amplitude CV (%)": cv(amps),
    "Opening (palms/s)": mean(events.map((e) => e.open)),
    "Closing (palms/s)": mean(closing),
    "Decrement (%)": 100 * (1 - mean(amps.slice(-2)) / mean(amps.slice(0, 2))),
    Hesitations: intervals.filter((x) => x > 1.5 * typical && x <= 2 * typical)
      .length,
    Pauses: intervals.filter((x) => x > 2 * typical).length,
    "Visible (%)": visibility,
    FPS: fps,
  };
}
export function guide(kind) {
  return kind === "Freehand"
    ? []
    : Array.from({ length: 601 }, (_, i) => {
        const f = i / 600,
          a = f * 6 * Math.PI;
        return kind === "Spiral"
          ? { x: 250 + 200 * f * Math.cos(a), y: 250 + 200 * f * Math.sin(a) }
          : {
              x: 40 + 420 * f,
              y: 250 + (kind === "Wave" ? 100 * Math.sin(a) : 0),
            };
      });
}
export function strokes(points, kind) {
  const ref = guide(kind),
    speed = [],
    acc = [],
    pressure = [],
    turns = [],
    errors = [];
  let length = 0,
    interruptions = 0,
    lastAngle;
  const path = points.map(({ x, y, t, p, start }, i) => {
    if (!Number.isFinite(x + y + t) || x < 0 || x > 500 || y < 0 || y > 500)
      throw Error("Invalid coordinates");
    if (p > 0) pressure.push(p);
    const err = ref.length
      ? Math.min(...ref.map((r) => Math.hypot(x - r.x, y - r.y)))
      : 0;
    errors.push(err);
    if (i && start) {
      interruptions++;
      lastAngle = undefined;
    } else if (i) {
      const prev = points[i - 1],
        dt = t - prev.t,
        dx = x - prev.x,
        dy = y - prev.y,
        d = Math.hypot(dx, dy);
      if (dt <= 0) throw Error("Invalid timing");
      length += d;
      if (!prev.start && speed.length)
        acc.push(Math.abs(d / dt - speed.at(-1).d) / dt);
      speed.push({ t, d: d / dt });
      if (d > 1) {
        const angle = Math.atan2(dy, dx);
        if (lastAngle !== undefined)
          turns.push(Math.acos(Math.cos(angle - lastAngle)));
        lastAngle = angle;
      }
    }
    return { x, y, t, start, err };
  });
  if (speed.length < 10 || length < 50 || !acc.length)
    throw Error("Trace a longer continuous stroke.");
  const metrics = {
    "Length (px)": length,
    "Speed (px/s)": mean(speed.map((s) => s.d)),
    "Abs acceleration (px/s²)": mean(acc),
    "Turns >45°": turns.filter((a) => a > Math.PI / 4).length,
    Interruptions: interruptions,
  };
  if (pressure.length) metrics.Pressure = mean(pressure);
  if (ref.length)
    Object.assign(metrics, {
      "Deviation (px)": mean(errors),
      "RMS error (px)": Math.sqrt(mean(errors.map((x) => x * x))),
    });
  return { path, speed, metrics };
}
export function sample(rate = 2) {
  return Array.from({ length: 241 }, (_, i) => {
    const t = i / 30,
      w = (1 - Math.cos(t * rate * 2 * Math.PI)) / 2,
      d = 0.12 + w * (0.83 - 0.016 * t);
    const hand = [
      [0.44, 0.88],
      [0.31, 0.76],
      [0.25, 0.62],
      [0.29, 0.49],
      [0.37, 0.405],
      [0.4, 0.53],
      [0.39, 0.38],
      [0.38, 0.36 - 0.15 * d],
      [0.37, 0.405 - 0.35 * d],
      [0.51, 0.52],
      [0.52, 0.33],
      [0.53, 0.21],
      [0.54, 0.11],
      [0.61, 0.55],
      [0.65, 0.39],
      [0.68, 0.27],
      [0.7, 0.19],
      [0.69, 0.62],
      [0.76, 0.52],
      [0.8, 0.43],
      [0.84, 0.36],
    ];
    return { t, d, hand };
  });
}
