"""Deterministic analysis. Every number and status reported as a fact is computed here, from cited lines; the language model never supplies facts."""
from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field
from typing import Any, Iterator

from .evidence import Evidence


@dataclass
class Finding:
    rule: str
    severity: str                      # blocker | symptom | warning | ok | info
    title: str
    meaning: str
    facts: dict[str, Any] = field(default_factory=dict)
    evidence: list[dict[str, Any]] = field(default_factory=list)
    occurrences: int = 0
    id: str = ""


# rule, severity, priority (lower = more likely the root cause), pattern, title, meaning
TEXT_RULES = (
    ("kernel_shared_memory", "blocker", 10, r"out of resource: shared memory, Required: (?P<required>\d+), Hardware limit: (?P<limit>\d+)",
     "GPU kernel needs more shared memory than the device has",
     "A per-kernel on-chip memory limit, not a shortage of VRAM: lowering GPU memory utilisation or context length cannot fix it. The kernel's tile sizes (source) or the hardware must change."),
    ("dtype_refused", "blocker", 11, r"model type '(?P<model_type>[\w-]+)' does not support (?P<dtype>float16)",
     "The engine refuses this precision for this model",
     "A deliberate numerical-stability guard. Use a supported precision; do not bypass the guard."),
    ("model_access", "blocker", 12, r"GatedRepoError|401 Client Error|Access to model [\w./-]+ is restricted",
     "The model could not be downloaded (gated or unauthorised)", "Accept the model licence and provide a token with read access through a secret store."),
    ("gpu_memory", "blocker", 13, r"CUDA out of memory|torch\.OutOfMemoryError",
     "GPU memory (VRAM) was exhausted", "Weights, KV cache and activations did not fit. Reduce context, concurrency or memory fraction, or add GPUs."),
    ("orchestration_type_error", "blocker", 14, r"TypeError: (?P<error>[\w.]+\(\) (?:got multiple values for|missing \d+ required|got an unexpected keyword)[^\n]{0,120})",
     "A defect in the calling code, before any GPU work", "A Python signature mismatch. Fix the caller; the GPU and model are not implicated by this line."),
    ("missing_index", "blocker", 15, r"The query requires an index|FAILED_PRECONDITION[^\n]{0,80}index",
     "A database query lacks its index", "The backend rejected the query; deploy the matching composite index."),
    ("parallelism_unsupported", "blocker", 16, r"UnsupportedParallelismError[^\n]{0,160}|BLOCKED_SDK_UNSUPPORTED",
     "The requested parallel layout is not supported", "The configuration is refused before GPU allocation. It must not be silently reduced."),
    ("insufficient_gpus", "blocker", 17, r"BLOCKED_INSUFFICIENT_GPUS|needs (?P<needed>\d+) GPUs, (?P<present>\d+) present",
     "Not enough GPUs for the requested layout", "TP x PP workers each need their own GPU."),
    ("nccl_warning", "warning", 40, r"NCCL WARN[^\n]{0,200}", "NCCL reported a warning", "Check the transport before blaming the model."),
    ("engine_init_failed", "symptom", 90, r"Engine core initialization failed", "The inference engine failed to start",
     "This line is generic. The cause is the first specific error before it."),
)
_COMPILED = [(r, s, p, re.compile(x), t, m) for r, s, p, x, t, m in TEXT_RULES]
PRIORITY = {r: p for r, _, p, _, _, _ in TEXT_RULES}
BAD_STATUS = ("FAIL", "PARTIAL", "INCONCLUSIVE", "PLAYGROUND_FAIL", "PLAYGROUND_PARTIAL")


def _clip(line: str) -> str:
    return line.strip()[:240]


def _text_findings(ev: Evidence) -> Iterator[Finding]:
    found: dict[tuple, Finding] = {}
    for name, text in ev.documents.items():
        for number, line in enumerate(text.splitlines(), 1):
            if len(line) > 20_000:
                line = line[:20_000]
            for rule, severity, _, pattern, title, meaning in _COMPILED:
                m = pattern.search(line)
                if not m:
                    continue
                facts = {k: int(v) if v.isdigit() else v for k, v in m.groupdict().items() if v is not None}
                if rule == "kernel_shared_memory":
                    facts["over_limit_bytes"] = facts["required"] - facts["limit"]
                key = (rule, tuple(sorted((k, v) for k, v in facts.items() if k != "error")))
                f = found.get(key)
                if f is None:
                    f = found[key] = Finding(rule, severity, title, meaning, facts)
                f.occurrences += 1
                if len(f.evidence) < 3 and all(e["file"] != name for e in f.evidence):
                    f.evidence.append({"file": name, "line": number, "excerpt": _clip(line)})
    detailed = {rule for rule, facts in found if facts}
    kept: dict[str, Finding] = {}
    for (rule, facts), f in found.items():
        if facts or rule not in detailed:
            yield f
        else:
            kept[rule] = f                                              # the same condition without numbers: fold into the detailed finding
    for rule, plain in kept.items():
        next(f for (r, facts), f in found.items() if r == rule and facts).occurrences += plain.occurrences


def _json_documents(ev: Evidence) -> Iterator[tuple[str, Any]]:
    for name, text in ev.documents.items():
        if ".json" in name.lower() and ".jsonl" not in name.lower():
            try:
                yield name, json.loads(text)
            except (ValueError, RecursionError):
                continue


def _statuses(data: dict) -> dict[str, tuple[str, str]]:
    out: dict[str, tuple[str, str]] = {}
    if isinstance(data.get("results"), dict):
        for k, v in data["results"].items():
            if isinstance(v, dict) and isinstance(v.get("status"), str):
                out[str(k)[:80]] = (v["status"][:40], str(v.get("reason", ""))[:240])
    if isinstance(data.get("layers"), dict):
        for k, v in data["layers"].items():
            if isinstance(v, str):
                out.setdefault(str(k)[:80], (v[:40], ""))
    return out


def _json_findings(ev: Evidence) -> Iterator[Finding]:
    for name, data in _json_documents(ev):
        if not isinstance(data, dict):
            continue
        cite = lambda excerpt: [{"file": name, "line": None, "excerpt": excerpt[:240]}]          # noqa: E731,B023
        statuses = _statuses(data)
        if statuses:
            tally: dict[str, int] = {}
            for status, _ in statuses.values():
                tally[status] = tally.get(status, 0) + 1
            bad = {k: v for k, v in statuses.items() if v[0] in BAD_STATUS or v[0].startswith("BLOCKED")}
            overall = str(data.get("overall", ""))[:60] or None
            yield Finding("recorded_verdicts", "warning" if bad else "info", "Verdicts recorded by the run",
                          "What the producing run itself recorded. Anything absent was not shown.",
                          {"overall": overall, "tally": tally, "not_passing": {k: v[0] for k, v in list(bad.items())[:12]}},
                          cite(f"overall={overall} tally={tally}"), len(statuses))
        jobs = data.get("jobs")
        if isinstance(jobs, list) and jobs and all(isinstance(j, dict) and "outcome" in j for j in jobs):
            verified = sum(1 for j in jobs if j.get("verified") is True and j.get("outcome") == "succeeded")
            yield Finding("jobs", "ok" if verified == len(jobs) else "warning", "End-to-end inference jobs",
                          "A job counts only when it succeeded and was read back.", {"jobs": len(jobs), "verified_succeeded": verified},
                          cite(f"{verified}/{len(jobs)} jobs succeeded and verified"), len(jobs))
        ranks = data.get("ranks")
        if data.get("backend") == "nccl" or (isinstance(ranks, list) and ranks and all(isinstance(r, dict) and r.get("backend") == "nccl" for r in ranks)):
            ok = data.get("ok") is True and data.get("all_reduce_match", True) is True
            yield Finding("nccl_preflight", "ok" if ok else "warning", "NCCL all-reduce preflight " + ("passed" if ok else "did not pass"),
                          "Shows the GPUs can communicate. It says nothing about whether the engine or model runs.",
                          {"ok": ok, "ranks": len(ranks or [])}, cite(f"ok={data.get('ok')} ranks={len(ranks or [])}"), 1)


def analyze(ev: Evidence) -> dict[str, Any]:
    findings = list(_text_findings(ev)) + list(_json_findings(ev))
    rank = {"blocker": 0, "symptom": 1, "warning": 2, "ok": 3, "info": 4}
    findings.sort(key=lambda f: (rank[f.severity], PRIORITY.get(f.rule, 50), -f.occurrences, json.dumps(f.facts, sort_keys=True, default=str)))
    for n, f in enumerate(findings, 1):
        f.id = f"F{n}"
    blockers = [f for f in findings if f.severity == "blocker"]
    symptoms = [f for f in findings if f.severity == "symptom"]
    notes = []
    if blockers and symptoms:
        notes.append(f"{symptoms[0].id} is a generic symptom; {blockers[0].id} is the specific error.")
    nccl_ok = next((f for f in findings if f.rule == "nccl_preflight" and f.severity == "ok"), None)
    if nccl_ok and blockers and blockers[0].rule in ("kernel_shared_memory", "dtype_refused"):
        notes.append(f"{nccl_ok.id} shows GPU communication works, so {blockers[0].id} is not a transport problem.")
    if symptoms and not blockers:
        notes.append("Only a generic failure was found: provide the earlier part of the engine log.")
    if not findings:
        notes.append("No known pattern matched. This is not evidence that the run succeeded.")
    return {"primary": blockers[0].id if blockers else None, "findings": [asdict(f) for f in findings], "notes": notes,
            "files": sorted(ev.documents), "skipped": ev.skipped[:50], "redactions": ev.redactions}


def compare_modes(ev: Evidence) -> list[dict[str, Any]]:
    """TP / PP comparison from per-mode result files. A value that was not measured stays None; nothing is estimated."""
    rows = []
    for name, d in _json_documents(ev):
        if not (isinstance(d, dict) and isinstance(d.get("tp"), int) and isinstance(d.get("pp"), int)):
            continue
        def get(*path):
            cur: Any = d
            for p in path:
                cur = cur.get(p) if isinstance(cur, dict) else None
            return cur if isinstance(cur, (int, float)) and not isinstance(cur, bool) else None
        offline = d.get("offline") if isinstance(d.get("offline"), dict) else {}
        rows.append({"file": name, "tp": d["tp"], "pp": d["pp"], "world_size": d.get("world_size"),
                     "offline_ok": offline.get("ok") if isinstance(offline.get("ok"), bool) else None,
                     "cold_start_s": get("cold_start_s"), "ttft_p50_s": get("benchmark", "sequential", "ttft_s", "p50"),
                     "e2e_p50_s": get("benchmark", "sequential", "e2e_s", "p50"),
                     "output_tokens_per_s_p50": get("benchmark", "sequential", "output_tokens_per_s", "p50")})
    return sorted(rows, key=lambda r: (r["pp"], r["tp"], r["file"]))
