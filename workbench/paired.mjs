// Prospective design only. There is no prediction or dataset pairing by similarity.
import { randomUUID } from "node:crypto";
import { readFileSync, statSync } from "node:fs";
const tasks = ["Tap", "Spiral", "Wave"];
const sides = ["Left", "Right"];
const splits = ["train", "validation", "test"];
const reasons = [
  "declined",
  "incomplete",
  "quality",
  "technical",
  "unavailable",
];
const version = "nt-paired-1";
const target = "same-hand-tapping-item-0-4";
const instrument = (x) => typeof x === "string" && /^i-[a-f0-9]{12}$/.test(x);
function check(v) {
  if (!v) throw Error("Prospective contract violation");
}
function shape(value, keys) {
  check(value && typeof value === "object" && !Array.isArray(value));
  check(
    Object.keys(value).length === keys.length &&
      keys.every((k) => Object.hasOwn(value, k)),
  );
}
function missing(value) {
  if (!value || !Object.hasOwn(value, "missing")) return false;
  shape(value, ["missing"]);
  check(reasons.includes(value.missing));
  return true;
}

function label(value) {
  if (missing(value)) return value;
  shape(value, ["target", "blinded", "ratings", "adjudication"]);
  check(value.target === target && value.blinded === true);
  check(Array.isArray(value.ratings) && value.ratings.length === 2);
  const seen = new Set();
  const verify = (r) => {
    shape(r, ["rater", "score"]);
    check(instrument(r.rater) && !seen.has(r.rater));
    seen.add(r.rater);
    check(Number.isInteger(r.score) && r.score >= 0 && r.score <= 4);
    return r.score;
  };
  const [a, b] = value.ratings.map(verify);
  if (a === b) check(value.adjudication === null);
  return { ...value, score: a === b ? a : verify(value.adjudication) };
}

function setup(v) {
  shape(v, ["camera", "pointer", "lighting", "mounted", "platform"]);
  check(["low", "even", "backlit", "unknown"].includes(v.lighting));
  check(["desktop", "phone", "tablet"].includes(v.platform));
  check(typeof v.mounted === "boolean");
  if (!missing(v.camera)) {
    shape(v.camera, ["instrument", "width", "height", "fps"]);
    check(instrument(v.camera.instrument));
    check(
      [v.camera.width, v.camera.height].every(
        (n) => Number.isInteger(n) && n > 0 && n <= 16384,
      ),
    );
    check(
      Number.isFinite(v.camera.fps) && v.camera.fps > 0 && v.camera.fps <= 480,
    );
  }
  if (!missing(v.pointer)) {
    shape(v.pointer, ["instrument", "device"]);
    check(
      instrument(v.pointer.instrument) &&
        ["mouse", "pen", "touch"].includes(v.pointer.device),
    );
  }
}

export function paired(
  db,
  cmd,
  cohort,
  arg,
  flag,
  { extract, sha, manifest, protocol },
) {
  const query = (s) => db.prepare(s);
  db.exec(`
    CREATE TABLE IF NOT EXISTS allocations (
      participant TEXT PRIMARY KEY REFERENCES people(id) ON DELETE CASCADE,
      partition TEXT NOT NULL CHECK(partition IN ('train','validation','test'))
    );
    CREATE TABLE IF NOT EXISTS visits (
      id TEXT PRIMARY KEY, participant TEXT REFERENCES allocations(participant) ON DELETE CASCADE,
      ordinal INTEGER NOT NULL, synthetic INTEGER NOT NULL, payload TEXT NOT NULL,
      UNIQUE(participant,ordinal)
    );
    CREATE TABLE IF NOT EXISTS visit_hashes (
      digest TEXT PRIMARY KEY, visit TEXT REFERENCES visits(id) ON DELETE CASCADE
    );
  `);
  const member =
    "SELECT id FROM people WHERE cohort=? AND id=? AND consented IS NOT NULL";
  if (cmd === "paired-assign") {
    check(query(member).get(cohort, arg) && splits.includes(flag));
    query("INSERT INTO allocations VALUES (?,?)").run(arg, flag);
    return { assigned: true };
  }
  if (cmd === "paired-audit") {
    const strata = new Map();
    const rows = query(
      "SELECT partition, v.participant, v.synthetic, v.payload FROM visits v JOIN allocations USING(participant) JOIN people p ON v.participant=p.id WHERE p.cohort=?",
    ).all(cohort);
    for (const row of rows) {
      const v = JSON.parse(row.payload);
      check(
        v.split === row.partition &&
          v.version === version &&
          v.protocol === protocol,
      );
      const key = JSON.stringify([
        row.partition,
        row.synthetic,
        v.manifest.build,
      ]);
      if (!strata.has(key))
        strata.set(key, {
          split: row.partition,
          synthetic: Boolean(row.synthetic),
          build: v.manifest.build,
          participants: new Set(),
          visits: 0,
          attempts: 0,
          observed: { Tap: 0, Spiral: 0, Wave: 0, rating: 0 },
          missing: {},
          ratedTapSpiral: 0,
          ratedTapWave: 0,
        });
      const s = strata.get(key);
      s.participants.add(row.participant);
      s.visits++;
      for (const side of sides)
        for (const attempt of v.hands[side]) {
          s.attempts++;
          for (const k of [...tasks, "rating"]) {
            if (!missing(attempt[k])) s.observed[k]++;
            else {
              const reason = k + "." + attempt[k].missing;
              s.missing[reason] = (s.missing[reason] || 0) + 1;
            }
          }
          if (!missing(attempt.Tap) && !missing(attempt.rating)) {
            if (!missing(attempt.Spiral)) s.ratedTapSpiral++;
            if (!missing(attempt.Wave)) s.ratedTapWave++;
          }
        }
    }
    return {
      version,
      target,
      learnedFusion: false,
      groups: Array.from(strata.values(), (s) => ({
        ...s,
        participants: s.participants.size,
      })),
    };
  }
  check(cmd === "paired-ingest" && statSync(arg).size <= 16 * 1024 * 1024);
  const v = JSON.parse(readFileSync(arg));
  shape(v, [
    "version",
    "participant",
    "ordinal",
    "split",
    "synthetic",
    "consent",
    "setup",
    "hands",
    "retest",
  ]);
  check(v.version === version && query(member).get(cohort, v.participant));
  check(
    query("SELECT partition FROM allocations WHERE participant=?").get(
      v.participant,
    )?.partition === v.split,
  );
  check(typeof v.synthetic === "boolean" && typeof v.retest === "boolean");
  shape(v.consent, ["record", "link", "rate", "active", "revision"]);
  check(
    [v.consent.record, v.consent.link, v.consent.rate, v.consent.active].every(
      (x) => x === true,
    ),
  );
  check(Number.isInteger(v.consent.revision) && v.consent.revision > 0);
  check(v.synthetic ? flag === "--simulation" : flag === "--approved-study");
  const prior = query(
    "SELECT ordinal,synthetic FROM visits WHERE participant=? ORDER BY ordinal DESC LIMIT 1",
  ).get(v.participant);
  check(v.ordinal === (prior?.ordinal ?? 0) + 1 && (!v.retest || prior));
  if (prior) check(Boolean(prior.synthetic) === v.synthetic);
  setup(v.setup);
  shape(v.hands, sides);
  const id = randomUUID(),
    hands = {},
    digests = [];
  for (const side of sides) {
    const attempts = v.hands[side];
    check(
      Array.isArray(attempts) && attempts.length >= 1 && attempts.length <= 10,
    );
    hands[side] = attempts.map((a, i) => {
      shape(a, ["hand", "repeat", ...tasks, "rating"]);
      check(a.hand === side && a.repeat === i + 1);
      const result = { hand: side, repeat: i + 1, rating: label(a.rating) };
      for (const k of tasks) {
        const input = a[k];
        if (missing(input)) {
          result[k] = input;
          continue;
        }
        const tap = k === "Tap",
          device = tap ? v.setup.camera : v.setup.pointer;
        check(!missing(device));
        shape(input, ["date", "trace"]);
        const recording = extract({
          ...input,
          kind: tap ? side : k,
          synthetic: v.synthetic,
          device: tap ? "webcam" : device.device,
          instrument: device.instrument,
          consent: true,
          retest: v.retest,
        });
        const values = input.trace.map((p) =>
          tap ? [p.t, p.d] : [p.t, p.x, p.y, p.start, p.p],
        );
        const digest = sha(JSON.stringify(values));
        check(!query("SELECT 1 FROM records WHERE tracehash=?").get(digest));
        digests.push(digest);
        // Retain the visit order and repeat index, never exact acquisition times.
        const { date, ...summary } = recording;
        result[k] = summary;
      }
      return result;
    });
  }
  const payload = {
    version,
    protocol,
    manifest,
    target,
    split: v.split,
    retest: v.retest,
    setup: v.setup,
    consent: v.consent,
    hands,
  };
  query("INSERT INTO visits VALUES (?,?,?,?,?)").run(
    id,
    v.participant,
    v.ordinal,
    Number(v.synthetic),
    JSON.stringify(payload),
  );
  for (const digest of digests)
    query("INSERT INTO visit_hashes VALUES (?,?)").run(digest, id);
  return {
    visit: id,
    ordinal: v.ordinal,
    observed: digests.length,
    learnedFusion: false,
  };
}
