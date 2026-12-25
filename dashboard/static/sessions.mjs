const $ = (id) => document.getElementById(id);
let key = "";
const escape = (s) =>
  String(s)
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;");
const local = () => JSON.parse(localStorage.getItem("nt.saved") || "[]");
const store = (data) => localStorage.setItem("nt.saved", JSON.stringify(data));
const date = (r) => new Date(r.date).toLocaleString();
const message = (s) => {
  $("notice").textContent = s;
};
const notice = '<div id="notice" role="status"></div>';
const compact = (r) => {
  const { id, kind, date, values, synthetic, note = "", path = [] } = r;
  return {
    id,
    kind,
    date,
    values,
    synthetic,
    note,
    points:
      r.points ||
      path
        .filter((_, i) => i % Math.ceil(path.length / 1200) === 0)
        .map((p) => [p.x, p.y, !!p.start]),
  };
};
async function api(route, method = "GET", data) {
  const res = await fetch("/api/v1/" + route, {
    method,
    headers: {
      Authorization: "Bearer " + key,
      "Content-Type": "application/json",
    },
    body: JSON.stringify(data),
  });
  if (!res.ok)
    throw Error("Request failed. Check access key, server and data.");
  return res.status === 204 ? null : res.json();
}
async function saved() {
  return key ? await api("sessions") : local();
}
function download(blob, name) {
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = "NeuroTrace-" + name;
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 5000);
}
export async function report(r, list, hands = []) {
  if (
    !r.synthetic &&
    !confirm(
      "Send summary measurements and any sampled drawing trajectory to the report server for PDF generation? Notes and camera frames are excluded.",
    )
  )
    return;
  try {
    const previous = (r.synthetic ? list : [...list, ...(await saved())])
      .filter(
        (p) => p.kind === r.kind && Date.parse(p.date) < Date.parse(r.date),
      )
      .sort((a, b) => Date.parse(b.date) - Date.parse(a.date))[0];
    const res = await fetch("/api/v1/report", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        current: { ...compact(r), note: "" },
        hands: hands.map((h) => ({ ...compact(h), note: "" })),
        previous: previous
          ? { ...compact(previous), points: [], note: "" }
          : null,
      }),
    });
    if (!res.ok) throw Error();
    download(await res.blob(), r.synthetic ? "synthetic.pdf" : "research.pdf");
  } catch {
    message("PDF unavailable. Check server connection and data.");
  }
}
export function savePanel(selection) {
  $("save").innerHTML =
    `<label>Session note <input id="note" maxlength="300" placeholder="Avoid personal details"></label><label><input id="consent" type="checkbox"> Save measurements, note and sampled drawing ${key ? "to my server account" : "in this browser"}.</label><button id="saveBtn">Save both tasks</button>`;
  $("saveBtn").onclick = async () => {
    if (!$("consent").checked) return message("Confirm storage consent first.");
    const sessions = selection.map((r) => ({
      ...compact(r),
      note: $("note").value,
    }));
    try {
      if (key)
        for (const session of sessions)
          await api("sessions", "POST", { consent: true, session });
      else
        store([
          ...local().filter((s) => !sessions.some((r) => r.id === s.id)),
          ...sessions,
        ]);
      message("Saved. Open History to review.");
    } catch {
      message("Unable to save. Check storage and server access.");
    }
  };
}
function filters(main, title) {
  main.innerHTML = `<h1>${title}</h1><p>Only compare similar capture conditions. Differences cannot establish disease progression or treatment response.</p><div class="row"><label>From <input type="date" id="from"></label><label>Through <input type="date" id="to"></label></div>${notice}<div id="items"></div>`;
}
async function timeline(main, demo, title, render) {
  filters(main, title);
  const items = $("items");
  try {
    const data = (demo || (await saved()))
      .map(compact)
      .sort((a, b) => Date.parse(a.date) - Date.parse(b.date));
    if (!items.isConnected) return;
    function update() {
      const rows = data.filter((r) => {
        const t = Date.parse(r.date);
        return (
          (!$("from").value || t >= Date.parse($("from").value + "T00:00")) &&
          (!$("to").value || t <= Date.parse($("to").value + "T23:59:59.999"))
        );
      });
      if (!rows.length) {
        items.textContent = "No saved sessions in this range.";
        return;
      }
      render(items, rows);
    }
    $("from").onchange = $("to").onchange = update;
    update();
  } catch {
    if (items.isConnected)
      message("History unavailable. Check account access.");
  }
}
export function historyPage(main, demo) {
  timeline(main, demo, "Session history", (items, rows) => {
    items.innerHTML =
      `<div class="row"><button id="json">Export JSON</button><button id="csv">Export CSV</button></div>` +
      rows
        .map(
          (r, i) =>
            `<article><div class="row between"><h2>${escape(r.kind)} · ${date(r)}</h2><button data-file="${i}">PDF</button>${demo ? "" : `<button data-erase="${i}">Delete</button>`}</div><p>${escape(r.note)}</p>${Object.entries(
              r.values,
            )
              .map(([k, v]) => escape(k) + " " + v.toFixed(2))
              .join(" · ")}</article>`,
        )
        .reverse()
        .join("");
    items
      .querySelectorAll("[data-file]")
      .forEach((b) => (b.onclick = () => report(rows[b.dataset.file], rows)));
    items.querySelectorAll("[data-erase]").forEach(
      (button) =>
        (button.onclick = async () => {
          if (!confirm("Delete this saved session?")) return;
          const id = rows[button.dataset.erase].id;
          try {
            if (key) await api("sessions/" + encodeURIComponent(id), "DELETE");
            else store(local().filter((r) => r.id !== id));
            if (items.isConnected) historyPage(main, demo);
          } catch {
            message("Could not delete session. Check account access.");
          }
        }),
    );
    $("json").onclick = () =>
      download(new Blob([JSON.stringify(rows, null, 2)]), "sessions.json");
    $("csv").onclick = () => {
      const quote = (v) =>
        '"' +
        String(v)
          .replace(/^[=+@\-\t\r]/, "'$&")
          .replaceAll('"', '""') +
        '"';
      const lines = rows.flatMap((r) =>
        Object.entries(r.values).map(([k, v]) =>
          [r.id, r.date, r.synthetic, r.kind, r.note, k, v]
            .map((x) => (typeof x === "number" ? x : quote(x)))
            .join(","),
        ),
      );
      download(
        new Blob([
          "id,date,synthetic,task,note,measurement,value\n" + lines.join("\n"),
        ]),
        "sessions.csv",
      );
    };
  });
}
export function compare(main, demo) {
  timeline(main, demo, "Progress comparison", (items, rows) => {
    const opts = rows
      .map(
        (r, i) =>
          `<option value="${i}">${escape(r.kind)} · ${date(r)}</option>`,
      )
      .join("");
    items.innerHTML = `<div class="grid"><label>Baseline <select id="a">${opts}</select></label><label>Compare <select id="b">${opts}</select></label></div><article id="diff"></article>`;
    $("b").value = rows.findLastIndex((r) => r.kind === rows[0].kind);
    function update() {
      const a = rows[$("a").value],
        b = rows[$("b").value];
      if (
        a.kind !== b.kind &&
        ![a, b].every((r) => ["Left", "Right"].includes(r.kind))
      ) {
        $("diff").textContent = "Select the same task or two hands.";
        return;
      }
      const keys = Object.keys(a.values).filter((k) => k in b.values);
      $("diff").innerHTML =
        `<h2>Baseline → comparison</h2><p>Quality passed for both entries. Select a measurement to explore the trend for ${escape(a.kind)}.</p><select aria-label="Metric" id="metric">${keys.map((k) => `<option>${escape(k)}</option>`).join("")}</select><div id="trend"></div>` +
        keys
          .map(
            (k) =>
              `<div class="metric"><span>${escape(k)}</span><b>${a.values[k].toFixed(2)} → ${b.values[k].toFixed(2)} (${(b.values[k] - a.values[k]).toFixed(2)})</b></div>`,
          )
          .join("");
      $("metric").onchange = () => {
        const k = $("metric").value,
          group = rows.filter((r) => r.kind === a.kind && k in r.values);
        const peak = Math.max(
          0.0001,
          ...group.map((r) => Math.abs(r.values[k])),
        );
        $("trend").innerHTML = group
          .map(
            (r) =>
              `<small>${date(r)} · ${r.values[k].toFixed(2)}</small><span class="bar" style="width:${(100 * Math.abs(r.values[k])) / peak}%"></span>`,
          )
          .join("");
      };
      $("metric").onchange();
    }
    $("a").onchange = $("b").onchange = update;
    update();
  });
}
export async function settings(main, demo) {
  main.innerHTML =
    "<h1>Privacy & settings</h1><article><h2>Data controls</h2><p>Camera and drawing capture run in this tab. Reload to discard unsaved traces. Consented local summaries persist on this device. PDF generation sends summaries and drawing coordinates to the server temporarily.</p></article>" +
    notice;
  if (demo)
    return message("Exit the synthetic demo to manage personal storage.");
  main.insertAdjacentHTML(
    "beforeend",
    '<article><button id="erase">Delete local history</button></article>',
  );
  const panel = $("erase");
  $("erase").onclick = () => {
    if (confirm("Delete all locally saved summaries?")) {
      localStorage.removeItem("nt.saved");
      message("Local history cleared.");
    }
  };
  const supported = await fetch("/api/v1/models")
    .then((res) => res.json())
    .then((data) => data.server_storage)
    .catch(() => false);
  if (!panel.isConnected) return;
  if (!supported) return message("Sessions are saved only in this browser.");
  main.insertAdjacentHTML(
    "beforeend",
    `<article><h2>Optional server account</h2><p>Keep your access key private. Anyone with it can read or delete this account. The key stays in memory until reload. There is no recovery. Local entries remain separate.</p>${key ? '<button id="out">Disconnect</button> <button id="delete">Delete server account and sessions</button>' : '<div class="row"><button id="create">Create account</button><input id="key" type="password" aria-label="Access key" placeholder="Access key"><button id="connect">Connect</button></div>'}</article>`,
  );
  if (key) {
    $("out").onclick = () => {
      key = "";
      settings(main);
    };
    $("delete").onclick = async () => {
      if (confirm("Delete this account permanently?"))
        try {
          await api("accounts", "DELETE");
          key = "";
          settings(main);
        } catch (e) {
          message(e.message);
        }
    };
  } else {
    $("create").onclick = async () => {
      try {
        key = (await api("accounts", "POST")).key;
        settings(main);
        message("Connected. Copy this key now and keep it safe — " + key);
      } catch (e) {
        message(e.message);
      }
    };
    $("connect").onclick = async () => {
      key = $("key").value.trim();
      if (!key) return message("Enter your key.");
      try {
        await saved();
        settings(main);
        message("Connected.");
      } catch (e) {
        key = "";
        message(e.message);
      }
    };
  }
}
