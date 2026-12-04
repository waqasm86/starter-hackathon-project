"use strict";
// All evidence and model text is inserted with textContent only: nothing from a log is ever interpreted as markup.
const $ = (id) => document.getElementById(id);
let last = null, lastRequest = null;

function el(tag, text, cls) {
  const n = document.createElement(tag);
  if (text !== undefined) n.textContent = text;
  if (cls) n.className = cls;
  return n;
}

async function post(body) {
  const r = await fetch("/api/analyze", { method: "POST", headers: { "Content-Type": "application/json", "X-GemmaOps": "1" }, body: JSON.stringify(body) });
  const data = await r.json();
  if (!r.ok) throw new Error(data.error || r.status);
  return data;
}

function render(data) {
  last = data;
  const { analysis, comparison, diagnosis } = data.report;
  $("results").hidden = false;
  $("notes").replaceChildren(...analysis.notes.map((n) => el("li", n)));
  $("findings").replaceChildren(...analysis.findings.map((f) => {
    const a = el("article", undefined, f.severity);
    a.append(el("h3", `${f.id} · ${f.severity}${f.id === analysis.primary ? " · primary" : ""} — ${f.title}`), el("p", f.meaning));
    if (Object.keys(f.facts).length) a.append(el("pre", JSON.stringify(f.facts)));
    for (const e of f.evidence) a.append(el("pre", `${e.file}${e.line ? ":" + e.line : ""}  ${e.excerpt}`));
    return a;
  }));
  $("comparison").replaceChildren();
  if (comparison.length) {
    const cols = ["tp", "pp", "offline_ok", "cold_start_s", "ttft_p50_s", "e2e_p50_s", "output_tokens_per_s_p50"];
    const t = el("table"), head = el("tr");
    head.append(...cols.map((c) => el("th", c)));
    t.append(head);
    for (const row of comparison) {
      const tr = el("tr");
      tr.append(...cols.map((c) => el("td", row[c] === null ? "not measured" : String(row[c]))));
      t.append(tr);
    }
    $("comparison").append(el("h3", "Parallel layouts (measured values only)"), t);
  }
  const d = $("diagnosis");
  d.replaceChildren();
  if (!diagnosis) return d.append(el("p", "Not asked. The findings above need no model."));
  d.append(el("p", `${diagnosis.status} · ${diagnosis.provenance || ""}`));
  if (diagnosis.status !== "OK") return d.append(el("p", diagnosis.reason || "no accepted output"));
  d.append(el("p", diagnosis.summary), el("p", diagnosis.explanation));
  d.append(el("p", `Confidence ${diagnosis.confidence}; ${diagnosis.agrees_with_analyzer ? "agrees" : "DISAGREES"} with the analyzer's primary finding.`));
  const ol = el("ol");
  for (const x of diagnosis.actions) {
    ol.append(el("li", `${x.action} [${x.finding_ids.join(", ")}] — ${x.why} Verify: ${x.verification}${x.needs_careful_review ? "  ⚠ review carefully: potentially destructive" : ""}`));
  }
  d.append(ol, el("p", "Unknown: " + (diagnosis.unknowns.join("; ") || "nothing listed")));
}

async function run(body) {
  const buttons = document.querySelectorAll("button");
  buttons.forEach((b) => (b.disabled = true));
  $("status").textContent = "Working…";
  try {
    render(await post(body));
    lastRequest = body;
    $("status").textContent = "Done.";
  } catch (e) {
    $("status").textContent = "Error: " + e.message;
  } finally {
    buttons.forEach((b) => (b.disabled = false));
  }
}

const toB64 = (file) => new Promise((resolve, reject) => {
  const r = new FileReader();
  r.onload = () => resolve({ name: file.name, b64: String(r.result).split(",")[1] || "" });
  r.onerror = () => reject(r.error);
  r.readAsDataURL(file);
});

function download(name, text, type) {
  const a = el("a");
  a.href = URL.createObjectURL(new Blob([text], { type }));
  a.download = name;
  a.click();
  URL.revokeObjectURL(a.href);
}

$("analyze").addEventListener("click", async () => {
  const files = [...$("files").files];
  if (!files.length) return ($("status").textContent = "Choose at least one file.");
  if (files.reduce((n, f) => n + f.size, 0) > 10_000_000) return ($("status").textContent = "The upload limit is 10 MB.");
  run({ files: await Promise.all(files.map(toB64)), use_model: $("use-model").checked });
});
$("run-example").addEventListener("click", () => run({ example: $("example").value, use_model: $("use-model").checked }));
$("check").addEventListener("click", () => lastRequest && run({ ...lastRequest, use_model: false, pasted_reply: $("reply").value }));
$("copy").addEventListener("click", () => last && navigator.clipboard.writeText(last.prompt).then(() => ($("status").textContent = "Prompt copied.")));
$("md").addEventListener("click", () => last && download("gemmaops-report.md", last.markdown, "text/markdown"));
$("json").addEventListener("click", () => last && download("gemmaops-report.json", JSON.stringify(last.report, null, 2), "application/json"));

fetch("/api/status").then((r) => r.json()).then((s) => {
  $("example").replaceChildren(...s.examples.map((n) => { const o = el("option", n); o.value = n; return o; }));
  if (s.model_backend) { $("use-model").disabled = false; $("use-model").checked = true; $("backend").textContent = `(${s.model_backend})`; }
});
