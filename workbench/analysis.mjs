// Group by instrument, task, mode and exact extraction build before comparing.
function mean(xs) {
  return xs.reduce((a, b) => a + b, 0) / xs.length;
}
function squares(xs) {
  const m = mean(xs);
  return xs.reduce((s, x) => s + (x - m) ** 2, 0);
}
function distribution(xs) {
  if (!xs.length) return null;
  xs.sort((a, b) => a - b);
  function quantile(q) {
    const i = q * (xs.length - 1);
    return xs[Math.floor(i)] + (i % 1) * (xs[Math.ceil(i)] - xs[Math.floor(i)]);
  }
  return {
    n: xs.length,
    mean: mean(xs),
    sd: xs.length > 1 ? Math.sqrt(squares(xs) / (xs.length - 1)) : null,
    q1: quantile(0.25),
    median: quantile(0.5),
    q3: quantile(0.75),
  };
}

// Two-way absolute agreement, single measure, two matched occasions ICC(A,1).
export function agreement(pairs) {
  const n = pairs.length;
  if (n < 5) return null;
  const values = pairs.flat();
  const subject = 2 * squares(pairs.map(mean));
  const visit = n * squares([0, 1].map((j) => mean(pairs.map((p) => p[j]))));
  const error = Math.max(0, squares(values) - subject - visit) / (n - 1);
  const ms = subject / (n - 1);
  const denom = ms + error + (2 * (visit - error)) / n;
  return denom > 0 ? (ms - error) / denom : null;
}

export function summarize(sessions) {
  const groups = Map.groupBy(sessions, (r) =>
    JSON.stringify([
      r.kind,
      r.device,
      r.instrument,
      r.protocol,
      r.model,
      r.build,
      r.synthetic,
    ]),
  );
  return Array.from(groups, ([key, records]) => {
    const [kind, device, instrument, protocol, model, build, synthetic] =
      JSON.parse(key);
    const participants = Map.groupBy(records, (r) => r.participant);
    const metrics = {};
    for (const k of new Set(records.flatMap((r) => Object.keys(r.values)))) {
      const baseline = [],
        changes = [],
        pairs = [];
      for (const group of participants.values()) {
        const visits = group.toSorted((a, b) => a.date.localeCompare(b.date));
        const first = visits[0].values[k],
          last = visits.at(-1).values[k];
        if (!Number.isFinite(first)) continue;
        baseline.push(first);
        if (visits.length > 1 && Number.isFinite(last))
          changes.push(last - first);
        // Only designated stable-state repeats on the same instrument.
        const second = visits[1];
        if (second?.retest && Number.isFinite(second.values[k]))
          pairs.push([first, second.values[k]]);
      }
      metrics[k] = {
        baseline: distribution(baseline),
        lastMinusFirst: distribution(changes),
        stablePairs: pairs.length,
        iccA1: agreement(pairs),
      };
    }
    return {
      kind,
      device,
      instrument,
      protocol,
      model,
      build,
      synthetic,
      participants: participants.size,
      records: records.length,
      metrics,
    };
  });
}
