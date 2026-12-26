import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import { spawnSync } from "node:child_process";
import {
  mkdtempSync,
  writeFileSync,
  readFileSync,
  unlinkSync,
  rmdirSync,
} from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { sample, guide, taps } from "../dashboard/static/motion.mjs";
import { agreement, summarize } from "../workbench/analysis.mjs";

const temp = mkdtempSync(join(tmpdir(), "nt-research-"));
const db = join(temp, "case.db"),
  input = join(temp, "batch.json"),
  output = join(temp, "export.json");
function cli(...args) {
  const { status, stdout, stderr } = spawnSync(
    process.execPath,
    ["--disable-warning=ExperimentalWarning", "workbench/cli.mjs", ...args],
    { encoding: "utf8", env: { ...process.env, NT_RESEARCH_DB: db } },
  );
  if (status !== 0) throw Error(stderr);
  return JSON.parse(stdout);
}
function batch(...records) {
  writeFileSync(input, JSON.stringify(records));
  return cli("ingest", cohort, input);
}
const { cohort } = cli("cohort");
try {
  const other = cli("cohort").cohort;
  assert.equal(cli("list").length, 2);
  assert.throws(() => cli("enroll", cohort));
  const { participant } = cli("enroll", cohort, "--consent");
  assert.equal(cli("members", other).length, 0);
  const { instrument } = cli("instrument");
  const hand = {
    participant,
    instrument,
    kind: "Right",
    synthetic: true,
    consent: true,
    device: "webcam",
    date: "2026-01-01T10:00:00.000Z",
    trace: sample(2),
  };
  const next = {
    ...hand,
    date: "2026-01-02T10:00:00.000Z",
    trace: sample(3),
    retest: true,
  };
  const drawing = {
    ...hand,
    kind: "Wave",
    device: "mouse",
    trace: guide("Wave").map((p, i) => ({ ...p, start: i === 0, t: i / 60 })),
  };
  assert.throws(() => batch(hand, { ...next, consent: false }));
  assert.throws(() => batch({ ...hand, device: "pen" }));
  assert.throws(() => batch({ ...drawing, trace: drawing.trace.slice(0, 3) }));
  assert.throws(() =>
    batch({ ...drawing, trace: drawing.trace.map((p) => ({ ...p, p: 0.5 })) }),
  );
  assert.equal(cli("experiments", cohort).length, 0);
  assert.throws(() => cli("ingest", other, input));
  assert.equal(batch(hand, next, drawing).count, 3);
  assert.throws(() => batch({ ...hand, date: "2026-01-03T10:00:00.000Z" }));
  assert.equal(cli("experiments", cohort).length, 1);
  const { groups } = cli("summary", cohort);
  assert.equal(groups.length, 2);
  const hz = groups.find((g) => g.kind === "Right").metrics["Frequency (Hz)"];
  assert.equal(hz.baseline.mean, taps(hand.trace)["Frequency (Hz)"]);
  assert.equal(hz.stablePairs, 1);
  assert.equal(hz.iccA1, null);
  assert.ok(Math.abs(hz.lastMinusFirst.mean - 1) < 0.06);
  assert.throws(() => cli("export", cohort, output));
  const receipt = cli("export", cohort, output, "--consent");
  assert.throws(() => cli("export", cohort, output, "--consent"));
  const payload = readFileSync(output, "utf8");
  assert.equal(
    createHash("sha256").update(payload).digest("hex"),
    receipt.sha256,
  );
  assert.equal(JSON.parse(payload).records.length, 3);
  for (const secret of [
    participant,
    instrument,
    hand.date,
    cohort,
    '"trace"',
    '"hand"',
  ])
    assert.ok(!payload.includes(secret));
  assert.throws(() => cli("withdraw", other, participant));
  assert.equal(cli("withdraw", cohort, participant).removed, true);
  assert.deepEqual(cli("summary", cohort).groups, []);
  const { byTask } = cli("compare");
  assert.equal(Object.values(byTask).flat().length, 14);
  const pairs = [1, 2, 3, 4, 5].map((x) => [x, x]);
  assert.equal(agreement(pairs), 1);
  assert.ok(agreement(pairs.map(([x]) => [x, x + 1])) < 1);
  assert.equal(agreement(pairs.map(() => [1, 1])), null);
  const record = { ...hand, values: { x: 1 } };
  assert.equal(
    summarize([
      record,
      { ...record, synthetic: false },
      { ...record, instrument: "second" },
    ]).length,
    3,
  );
  console.log(
    "Research workbench transaction, privacy, parity, grouping and ICC tests passed.",
  );
} finally {
  for (const f of [db, input, output]) {
    try {
      unlinkSync(f);
    } catch (e) {
      if (e.code !== "ENOENT") throw e;
    }
  }
  rmdirSync(temp);
}
