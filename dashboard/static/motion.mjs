const mean = (a) => a.reduce((x, y) => x + y, 0) / a.length;
const cv = (a) =>
  (100 * Math.sqrt(mean(a.map((x) => (x - mean(a)) ** 2)))) / mean(a);
const diff = (a) => a.slice(1).map((x, i) => x - a[i]);
const rms = (a) => Math.sqrt(mean(a.map((x) => x * x)));
const decrement = (a) => 100 * (1 - mean(a.slice(-2)) / mean(a.slice(0, 2)));

// Use observed intervals and derivative midpoints. Skip very short intervals
// and dropped-frame windows for derivatives rather than filling in landmarks.
function kinetics(values, times) {
  let a = values,
    t = times;
  const result = {};
  for (const key of [
    "RMS velocity (palms/s)",
    "RMS acceleration (palms/s²)",
    "RMS jerk (palms/s³)",
  ]) {
    a = diff(a).map((d, i) => {
      const dt = t[i + 1] - t[i];
      return dt >= 0.005 && dt <= 0.1 ? d / dt : NaN;
    });
    t = t.slice(1).map((v, i) => (v + t[i]) / 2);
    const usable = a.filter(Number.isFinite);
    if (usable.length < a.length * 0.8) break;
    result[key] = rms(usable);
  }
  return result;
}

// Windowed Fourier projection at actual sample times, 0.5–6 Hz.
function peakFrequency(values, times) {
  const duration = times.at(-1) - times[0],
    center = mean(values);
  const signal = values.map(
    (d, i) =>
      (d - center) *
      Math.sin((Math.PI * (times[i] - times[0])) / duration) ** 2,
  );
  let best = 0,
    hz;
  for (let k = Math.ceil(0.5 * duration); k <= 6 * duration; k++) {
    let x = 0,
      y = 0;
    for (let i = 0; i < signal.length; i++) {
      const angle = (2 * Math.PI * k * (times[i] - times[0])) / duration;
      x += signal[i] * Math.cos(angle);
      y += signal[i] * Math.sin(angle);
    }
    if (x * x + y * y > best) {
      best = x * x + y * y;
      hz = k / duration;
    }
  }
  return hz;
}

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
      seconds > 8.25 ||
      times[0] < 0 ||
      times[0] > 0.25 ||
      times.at(-1) < 7.75 ||
      times.at(-1) > 8.25 ||
      valid.some((r) => r.d < 0 || r.d > 4) ||
      rows.some(
        (r, i) => !Number.isFinite(r.t) || (i && r.t <= rows[i - 1].t),
      ) ||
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
    up = false,
    onset;
  const events = [];
  for (let i = 1; i < smooth.length; i++) {
    if (!up) {
      if (smooth[i] < smooth[low]) low = i;
      if (smooth[i] - smooth[low] > 0.14) {
        onset ??= times[i];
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
  const speeds = events.map((e) => e.open);
  const motion = kinetics(smooth, times);
  const jerk = motion["RMS jerk (palms/s³)"];
  if (Number.isFinite(jerk))
    motion["Normalized jerk"] = (jerk * mean(intervals) ** 3) / mean(amps);
  const drift = valid.map((r) => r.wrist).filter(Boolean);
  let maxShift = 0;
  for (let i = 1; i < drift.length; i++) {
    const [x, y, palm] = drift[i],
      [a, b, previous] = drift[i - 1];
    maxShift = Math.max(
      maxShift,
      Math.hypot(x - a, y - b) / Math.min(palm, previous),
    );
  }
  if (maxShift > 0.65)
    throw Error(
      "Hand or camera moved abruptly. Rest your wrist and keep the camera still.",
    );
  return {
    ...motion,
    ...(drift.length ? { "Max wrist shift (palms)": maxShift } : {}),
    "Max gap (ms)": 1000 * Math.max(...gaps),
    "Duration (s)": seconds,
    "Speed decrement (%)": decrement(speeds),
    "Onset delay (ms)": 1000 * onset,
    "Peak frequency (Hz)": peakFrequency(smooth, times),
    Taps: events.length,
    "Frequency (Hz)": 1 / mean(intervals),
    "Interval (ms)": 1000 * mean(intervals),
    "Rhythm CV (%)": cv(intervals),
    "Amplitude (palms)": mean(amps),
    "Amplitude CV (%)": cv(amps),
    "Opening (palms/s)": mean(events.map((e) => e.open)),
    "Closing (palms/s)": mean(closing),
    "Decrement (%)": decrement(amps),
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
  if (
    !["Line", "Spiral", "Wave", "Freehand"].includes(kind) ||
    !Array.isArray(points) ||
    points.length > 10000
  )
    throw Error("Unsupported drawing");
  const ref = guide(kind),
    covered = new Set(),
    segments = [],
    speed = [],
    acc = [],
    pressure = [],
    turns = [],
    errors = [];
  let length = 0,
    interruptions = 0,
    lastAngle;
  const path = points.map(({ x, y, t, p, start }, i) => {
    if (
      ![x, y, t].every(Number.isFinite) ||
      t < 0 ||
      (i && points[i - 1].t >= t) ||
      (p != null && (!Number.isFinite(p) || p < 0 || p > 1)) ||
      x < 0 ||
      x > 500 ||
      y < 0 ||
      y > 500
    )
      throw Error("Invalid coordinates");
    if (p > 0) pressure.push(p);
    let err = ref.length ? Infinity : 0;
    for (let j = 0; j < ref.length; j++) {
      const d = Math.hypot(x - ref[j].x, y - ref[j].y);
      err = Math.min(err, d);
      if (d <= 25) covered.add(j);
    }
    if (!i || start)
      segments.push({ start: t, length: 0, samples: 0, squaredError: 0 });
    const segment = segments.at(-1);
    segment.end = t;
    segment.samples++;
    segment.squaredError += err ** 2;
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
      segment.length += d;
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
  const duration = points.at(-1).t - points[0].t;
  const metrics = {
    "Duration (s)": duration,
    "Event rate (Hz)": (points.length - 1) / duration,
    "Length (px)": length,
    "Speed (px/s)": mean(speed.map((s) => s.d)),
    "Abs acceleration (px/s²)": mean(acc),
    "Turns >45°": turns.filter((a) => a > Math.PI / 4).length,
    Interruptions: interruptions,
  };
  if (pressure.length && pressure.some((p) => p !== 0.5))
    metrics.Pressure = mean(pressure);
  if (ref.length) {
    if (covered.size / ref.length < 0.65)
      throw Error("Trace the entire guide from start to finish.");
    Object.assign(metrics, {
      "Guide coverage (%)": (100 * covered.size) / ref.length,
      "Deviation (px)": mean(errors),
      "RMS error (px)": Math.sqrt(mean(errors.map((x) => x * x))),
    });
  }
  if (
    !Object.values(metrics).every(
      (v) => Number.isFinite(v) && Math.abs(v) <= 1e12,
    )
  )
    throw Error("Unusable event timing");
  return {
    path,
    speed,
    metrics,
    segments: segments.map(({ squaredError, ...stroke }) => ({
      ...stroke,
      ...(ref.length
        ? { rmsError: Math.sqrt(squaredError / stroke.samples) }
        : {}),
    })),
  };
}
// Landing illustration only. Rotate fixed-length segments in the 440 × 400 canvas.
export function previewFrames() {
  return sample().map(({ t, hand }) => {
    const open = (1 - Math.cos(3 * Math.PI * t)) / 2;
    function joint(i, length, closed, extended) {
      const angle = ((closed + (extended - closed) * open) * Math.PI) / 180;
      const [x, y] = hand[i - 1];
      hand[i] = [
        x + (length * Math.sin(angle)) / 440,
        y - (length * Math.cos(angle)) / 400,
      ];
    }
    joint(2, 58, -31, -52);
    joint(3, 51, -22, -38);
    joint(4, 42, 10, -12);
    joint(6, 60, -18, -7);
    joint(7, 43, -76, -9);
    joint(8, 32, -136, -12);
    const distance = (a, b) =>
      Math.hypot(
        (hand[a][0] - hand[b][0]) * 440,
        (hand[a][1] - hand[b][1]) * 400,
      );
    return { t, hand, d: distance(4, 8) / distance(0, 9) };
  });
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
