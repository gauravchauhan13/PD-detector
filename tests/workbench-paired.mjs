import assert from "node:assert/strict";
import { spawnSync } from "node:child_process";
import { mkdtempSync, writeFileSync, unlinkSync, rmdirSync } from "node:fs";
import { join } from "node:path";
import { tmpdir } from "node:os";
import { DatabaseSync } from "node:sqlite";
import { sample, guide } from "../dashboard/static/motion.mjs";

const tmp = mkdtempSync(join(tmpdir(), "prospective-"));
const db = join(tmp, "study.db"),
  file = join(tmp, "visit.json");
function cli(...args) {
  const { status, stdout, stderr } = spawnSync(
    process.execPath,
    ["workbench/cli.mjs", ...args],
    { encoding: "utf8", env: { ...process.env, NT_RESEARCH_DB: db } },
  );
  if (status) throw Error(stderr);
  return JSON.parse(stdout);
}

try {
  const { cohort } = cli("cohort");
  const { participant } = cli("enroll", cohort, "--consent");
  const alias = () => cli("instrument").instrument;
  const missing = { missing: "declined" };
  const date = "2026-01-01T00:00:00.000Z";
  const Tap = { date, trace: sample().map(({ t, d }) => ({ t, d })) };
  const Spiral = {
    date: "2026-01-01T00:05:00.000Z",
    trace: guide("Spiral").map((p, i) => ({ ...p, t: i / 60, start: i === 0 })),
  };
  const rating = {
    target: "same-hand-tapping-item-0-4",
    blinded: true,
    ratings: [
      { rater: alias(), score: 1 },
      { rater: alias(), score: 2 },
    ],
    adjudication: { rater: alias(), score: 1 },
  };
  const left = { hand: "Left", repeat: 1, Tap, Spiral, Wave: missing, rating };
  const right = {
    hand: "Right",
    repeat: 1,
    Tap: missing,
    Spiral: missing,
    Wave: missing,
    rating: missing,
  };
  const v = {
    version: "nt-paired-1",
    participant,
    ordinal: 1,
    split: "train",
    synthetic: true,
    retest: false,
    consent: {
      record: true,
      link: true,
      rate: true,
      active: true,
      revision: 1,
    },
    setup: {
      camera: { instrument: alias(), width: 640, height: 480, fps: 30 },
      pointer: { instrument: alias(), device: "mouse" },
      lighting: "even",
      mounted: true,
      platform: "desktop",
    },
    hands: { Left: [left], Right: [right] },
  };
  const ingest = (value, flag = "--simulation") => {
    writeFileSync(file, JSON.stringify(value));
    return cli("paired-ingest", cohort, file, flag);
  };
  assert.throws(() => ingest(v));
  cli("paired-assign", cohort, participant, "train");
  assert.throws(() => cli("paired-assign", cohort, participant, "test"));
  for (const mutate of [
    (x) => (x.split = "test"),
    (x) => (x.synthetic = false),
    (x) => (x.consent.link = false),
    (x) => (x.hands.Left[0].rating.target = "diagnosis"),
    (x) => (x.hands.Left[0].rating.adjudication = null),
    (x) => (x.hands.Left[0].rating.ratings[0].score = 5),
    (x) => (x.hands.Right[0].hand = "Left"),
    (x) => (x.hands.Right[0].Tap = Tap),
    (x) => (x.ordinal = 3),
    (x) => delete x.hands.Right,
    (x) => (x.setup.pointer = { missing: "technical" }),
  ]) {
    const bad = structuredClone(v);
    mutate(bad);
    assert.throws(() => ingest(bad));
  }
  assert.equal(ingest(v).observed, 2);
  assert.throws(() => ingest(v));
  assert.throws(() => ingest({ ...v, ordinal: 2 }));
  ingest({
    ...v,
    ordinal: 2,
    retest: true,
    hands: { Left: [{ ...right, hand: "Left" }], Right: [right] },
  });
  const audit = cli("paired-audit", cohort);
  assert.equal(audit.learnedFusion, false);
  assert.equal(audit.groups[0].ratedTapSpiral, 1);
  assert.equal(audit.groups[0].ratedTapWave, 0);
  assert.equal(audit.groups[0].participants, 1);
  assert.equal(audit.groups[0].attempts, 4);
  assert.equal(audit.groups[0].missing["Tap.declined"], 3);
  const storage = new DatabaseSync(db, { readOnly: true });
  const { payload } = storage
    .prepare("SELECT payload FROM visits WHERE ordinal=1")
    .get();
  assert.ok(!payload.includes('"trace"') && !payload.includes(date));
  storage.close();
  cli("withdraw", cohort, participant);
  assert.deepEqual(cli("paired-audit", cohort).groups, []);
  console.log(
    "Synthetic prospective protocol validation, missingness, allocation and withdrawal passed.",
  );
} finally {
  for (const f of [file, db])
    try {
      unlinkSync(f);
    } catch (e) {
      if (e.code !== "ENOENT") throw e;
    }
  rmdirSync(tmp);
}
