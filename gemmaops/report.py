"""Markdown and JSON reports. Log excerpts and model text are quoted so they cannot restructure the document."""
from __future__ import annotations

import json
from typing import Any


def _inline(text: Any) -> str:
    s = " ".join(str(text).split())
    for ch in "\\`*_[]<>#|":
        s = s.replace(ch, "\\" + ch)
    return s


def _code(text: str) -> str:
    return "    " + " ".join(text.split())


def to_json(report: dict[str, Any]) -> str:
    return json.dumps(report, indent=1, default=str)


def to_markdown(report: dict[str, Any]) -> str:
    a, d = report["analysis"], report.get("diagnosis")
    out = ["# GemmaOps diagnostic report", "", "## Computed findings (deterministic)", ""]
    for n in a["notes"]:
        out.append(f"> {_inline(n)}")
    for f in a["findings"]:
        out += ["", f"### {f['id']} · {f['severity']} · {_inline(f['title'])}" + (" (primary)" if f["id"] == a["primary"] else ""), "",
                _inline(f["meaning"]), "", f"Occurrences: {f['occurrences']}. Facts:", "", _code(json.dumps(f["facts"], default=str)), ""]
        out += [_code(f"{e['file']}{':' + str(e['line']) if e['line'] else ''}  {e['excerpt']}") for e in f["evidence"]]
    if report.get("comparison"):
        cols = ("tp", "pp", "offline_ok", "cold_start_s", "ttft_p50_s", "e2e_p50_s", "output_tokens_per_s_p50")
        out += ["", "## Parallel layouts (measured values only)", "", "| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
        out += ["| " + " | ".join("not measured" if r[c] is None else _inline(r[c]) for c in cols) + " |" for r in report["comparison"]]
    out += ["", "## Gemma explanation (advice, not fact)", ""]
    if not d or d["status"] != "OK":
        out.append(f"No accepted model output: {_inline((d or {}).get('reason', 'no model backend was used'))}")
    else:
        out += [f"Source: {_inline(d['provenance'])} · confidence: {d['confidence']} · agrees with the analyzer's primary finding: {d['agrees_with_analyzer']}", "",
                _inline(d["summary"]), "", _inline(d["explanation"]), ""]
        for i, x in enumerate(d["actions"], 1):
            flag = " **Review carefully: potentially destructive.**" if x["needs_careful_review"] else ""
            out.append(f"{i}. {_inline(x['action'])} ({', '.join(x['finding_ids'])}) — {_inline(x['why'])} Verify: {_inline(x['verification'])}{flag}")
        out += ["", "Unknown: " + ("; ".join(_inline(u) for u in d["unknowns"]) or "nothing listed")]
    out += ["", "## Input", "", f"Files: {_inline(', '.join(a['files']))}", f"Skipped: {len(a['skipped'])} · redactions: {_inline(a['redactions'] or 'none')}", ""]
    return "\n".join(out)
