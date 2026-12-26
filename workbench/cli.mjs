import { paired } from "./paired.mjs";
import { DatabaseSync } from "node:sqlite";
import { randomUUID, createHash } from "node:crypto";
import { readFileSync, mkdirSync, statSync, writeFileSync } from "node:fs";
import { dirname, resolve } from "node:path";
import { taps, strokes } from "../dashboard/static/motion.mjs";
import { summarize } from "./analysis.mjs";

const sha = (x) => createHash("sha256").update(x).digest("hex");
const fileHash = (url) => sha(readFileSync(new URL(url, import.meta.url)));
const build = fileHash("../dashboard/static/motion.mjs");
const manifest = {
  node: process.version,
  build,
  paired: fileHash("paired.mjs"),
  analysis: fileHash("analysis.mjs"),
  cli: fileHash("cli.mjs"),
};
const protocol = "nt-motion-2";
const root = resolve(
  process.env.NT_RESEARCH_DB || "scratch/workbench/research.db",
);

class InputError extends Error {}
function requireValid(value, message = "Invalid command or data") {
  if (!value) throw new InputError(message);
}
function extract(r) {
  const hand = ["Left", "Right"].includes(r.kind);
  requireValid(typeof r.synthetic === "boolean" && r.consent === true);
  requireValid(typeof r.retest === "boolean" || r.retest === undefined);
  requireValid(["Left", "Right", "Wave", "Spiral"].includes(r.kind));
  requireValid(
    (hand ? ["webcam", "video"] : ["mouse", "pen", "touch"]).includes(r.device),
  );
  requireValid(/^i-[0-9a-f]{12}$/.test(r.instrument));
  requireValid(
    typeof r.date === "string" && new Date(r.date).toISOString() === r.date,
  );
  const trace = r.trace;
  requireValid(
    Array.isArray(trace) && trace.length > 0 && trace.length <= 10000,
  );
  for (const [i, p] of trace.entries()) {
    requireValid(
      Number.isFinite(p.t) && p.t >= 0 && (!i || p.t > trace[i - 1].t),
    );
    if (hand) requireValid(p.d === null || (Number.isFinite(p.d) && p.d >= 0));
    else {
      requireValid(
        Number.isFinite(p.x) &&
          Number.isFinite(p.y) &&
          typeof p.start === "boolean" &&
          (i || p.start),
      );
      requireValid(
        p.p == null ||
          (r.device === "pen" && Number.isFinite(p.p) && p.p >= 0 && p.p <= 1),
      );
    }
  }
  const values = hand ? taps(trace) : strokes(trace, r.kind).metrics;
  requireValid(Object.values(values).every(Number.isFinite));
  return {
    id: randomUUID(),
    date: r.date,
    kind: r.kind,
    values,
    synthetic: r.synthetic,
    device: r.device,
    instrument: r.instrument,
    protocol,
    model: "none",
    build,
    retest: r.retest ?? false,
  };
}
function compare() {
  const csv = readFileSync(
    new URL("../results/benchmarks/phase0/summary.csv", import.meta.url),
    "utf8",
  );
  const [header, ...lines] = csv.trim().split(/\r?\n/);
  const fields = header.split(",");
  // Only the project's generated numeric table with simple unquoted identifiers.
  const rows = lines.map((line) => {
    const cells = line.split(",");
    requireValid(cells.length === fields.length && !line.includes('"'));
    const row = Object.fromEntries(fields.map((k, i) => [k, cells[i]]));
    requireValid(["tap", "sst", "dst"].includes(row.task));
    requireValid(["mae", "roc_auc"].includes(row.primary_metric));
    requireValid(
      row[row.primary_metric] &&
        Number.isFinite(Number(row[row.primary_metric])),
    );
    return row;
  });
  return { source: sha(csv), byTask: Object.groupBy(rows, (r) => r.task) };
}

function run(db, [cmd, a, b, c]) {
  const query = (sql) => db.prepare(sql);
  if (cmd === "cohort") {
    const id = randomUUID();
    query("INSERT INTO cohorts VALUES (?)").run(id);
    return { cohort: id };
  }
  if (cmd === "list") return query("SELECT id FROM cohorts").all();
  if (cmd === "compare") return compare();
  if (cmd === "instrument")
    return { instrument: "i-" + randomUUID().replaceAll("-", "").slice(0, 12) };
  requireValid(
    query("SELECT id FROM cohorts WHERE id=?").get(a),
    "Unknown cohort",
  );
  if (cmd.startsWith("paired-")) {
    try {
      return paired(db, cmd, a, b, c, { extract, sha, manifest, protocol });
    } catch {
      throw new InputError(
        "Prospective request rejected. Verify consent, partition, visit sequence, task quality and identifiers.",
      );
    }
  }
  if (cmd === "enroll") {
    requireValid(b === "--consent", "Enrollment requires --consent");
    const id = randomUUID();
    query("INSERT INTO people VALUES (?,?,?)").run(
      id,
      a,
      new Date().toISOString(),
    );
    return { participant: id };
  }
  if (cmd === "members")
    return query("SELECT id FROM people WHERE cohort=?").all(a);
  if (cmd === "withdraw") {
    requireValid(
      query("DELETE FROM people WHERE cohort=? AND id=?").run(a, b).changes ===
        1,
    );
    return { removed: true };
  }
  if (cmd === "ingest") {
    requireValid(statSync(b).size <= 16 * 1024 * 1024);
    const raw = readFileSync(b);
    const records = JSON.parse(raw);
    requireValid(
      Array.isArray(records) && records.length > 0 && records.length <= 1000,
    );
    const exp = randomUUID();
    const config = {
      ...manifest,
      protocol,
      source: sha(raw),
      count: records.length,
      created: new Date().toISOString(),
    };
    query("INSERT INTO experiments VALUES (?,?,?)").run(
      exp,
      a,
      JSON.stringify(config),
    );
    for (const [i, r] of records.entries()) {
      try {
        requireValid(
          query("SELECT id FROM people WHERE id=? AND cohort=?").get(
            r.participant,
            a,
          ),
        );
        const result = extract(r);
        const values = r.trace.map((p) =>
          ["Left", "Right"].includes(r.kind)
            ? [p.t, p.d]
            : [p.t, p.x, p.y, p.start, p.p],
        );
        query("INSERT INTO records VALUES (?,?,?,?,?,?)").run(
          exp,
          r.participant,
          result.date,
          result.kind,
          sha(JSON.stringify(values)),
          JSON.stringify(result),
        );
      } catch {
        throw new InputError(
          "Batch rejected at record " +
            (i + 1) +
            ". Check membership, consent, duplicate data and recording quality.",
        );
      }
    }
    return { experiment: exp, ...config };
  }
  if (cmd === "experiments")
    return query("SELECT id,config FROM experiments WHERE cohort=?")
      .all(a)
      .map((r) => ({ id: r.id, ...JSON.parse(r.config) }));
  const sessions = query(
    "SELECT participant,summary FROM records JOIN people ON participant=people.id WHERE cohort=? ORDER BY stamp",
  )
    .all(a)
    .map((r) => ({ participant: r.participant, ...JSON.parse(r.summary) }));
  if (cmd === "summary") return { manifest, groups: summarize(sessions) };
  if (cmd === "export") {
    requireValid(c === "--consent", "Export requires --consent");
    const people = new Map(),
      instruments = new Map();
    const records = sessions.map(
      ({ id, date, participant, instrument, ...r }) => {
        if (!people.has(participant))
          people.set(participant, { alias: randomUUID(), ordinal: 0 });
        if (!instruments.has(instrument))
          instruments.set(instrument, randomUUID());
        const person = people.get(participant);
        return {
          ...r,
          participant: person.alias,
          instrument: instruments.get(instrument),
          visit: ++person.ordinal,
        };
      },
    );
    const payload = JSON.stringify({ manifest, records }) + "\n";
    writeFileSync(b, payload, { flag: "wx", mode: 0o600 });
    return { sha256: sha(payload), count: records.length };
  }
  throw new InputError("Unknown command");
}

let db;
try {
  mkdirSync(dirname(root), { recursive: true, mode: 0o700 });
  db = new DatabaseSync(root);
  db.exec(`PRAGMA foreign_keys=ON; PRAGMA secure_delete=ON;
  CREATE TABLE IF NOT EXISTS cohorts(id TEXT PRIMARY KEY);
  CREATE TABLE IF NOT EXISTS people(id TEXT PRIMARY KEY,cohort TEXT REFERENCES cohorts(id),consented TEXT);
  CREATE TABLE IF NOT EXISTS experiments(id TEXT PRIMARY KEY,cohort TEXT REFERENCES cohorts(id),config TEXT);
  CREATE TABLE IF NOT EXISTS records(experiment TEXT REFERENCES experiments(id),
    participant TEXT REFERENCES people(id) ON DELETE CASCADE, stamp TEXT, kind TEXT,
    tracehash TEXT UNIQUE,summary TEXT, UNIQUE(participant,stamp,kind));
  BEGIN IMMEDIATE;`);
  const output = run(db, process.argv.slice(2));
  db.exec("COMMIT");
  console.log(JSON.stringify(output, null, 2));
} catch (e) {
  console.error(
    JSON.stringify({
      error:
        e instanceof InputError
          ? e.message
          : "Operation failed. Check arguments, input files and database access.",
    }),
  );
  process.exitCode = 1;
} finally {
  db?.close();
}
