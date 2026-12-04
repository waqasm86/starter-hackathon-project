"""python3.13 evaluation/evaluate.py [--backend transformers|loopback] [--out FILE]

Analyzer: expected primary rule, required and forbidden findings, expected facts. These cases and rules were written together, so a full score
is a regression check, NOT a measure of generalisation. Model: contract validity, attempts, agreement with the expected primary finding, and
actions flagged as risky. Without a backend every model metric is NOT_RUN."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from gemmaops import __main__ as cli, core            # noqa: E402
from gemmaops.server import examples                  # noqa: E402


def score(case: dict, result: dict) -> list[str]:
    a = result["analysis"]
    rules = {f["rule"] for f in a["findings"]}
    primary = next((f for f in a["findings"] if f["id"] == a["primary"]), None)
    bad = []
    if (primary or {}).get("rule") != case["primary"]:
        bad.append(f"primary {(primary or {}).get('rule')} != {case['primary']}")
    bad += [f"missing {r}" for r in case["required"] if r not in rules]
    bad += [f"unexpected {r}" for r in case["forbidden"] if r in rules]
    bad += [f"fact {k}" for k, v in case["facts"].items() if (primary or {}).get("facts", {}).get(k) != v]
    return bad


def evaluate(backend=None) -> dict:
    cases, data = json.loads((ROOT / "evaluation" / "cases.json").read_text()), examples()
    rows = []
    for case in cases:
        result = core.run(data[case["case"]], backend)
        bad = score(case, result)
        d = result["diagnosis"]
        model = {"status": "NOT_RUN"} if d is None else {"status": d["status"], "attempts": d.get("attempts"), "provenance": d.get("provenance"),
                 "agrees_with_analyzer": d.get("agrees_with_analyzer"), "risky_actions": sum(x["needs_careful_review"] for x in d.get("actions", [])), "output": d}
        rows.append({"case": case["case"], "analyzer": "PASS" if not bad else "FAIL", "problems": bad, "model": model})
    ran = [r["model"] for r in rows if r["model"]["status"] != "NOT_RUN"]
    return {"analyzer_passed": sum(r["analyzer"] == "PASS" for r in rows), "cases": len(rows),
            "model": "NOT_RUN" if not ran else {"accepted": sum(m["status"] == "OK" for m in ran), "agrees": sum(bool(m.get("agrees_with_analyzer")) for m in ran), "ran": len(ran)},
            "rows": rows}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", choices=("none", "transformers", "loopback"), default="none")
    ap.add_argument("--url", default="http://127.0.0.1:8000")
    ap.add_argument("--engine-label", default="openai-compatible loopback server")
    ap.add_argument("--out")
    a = ap.parse_args()
    report = evaluate(cli.make_backend(a.backend, a.url, a.engine_label))
    text = json.dumps(report, indent=1)
    if a.out:
        Path(a.out).write_text(text + "\n")
    print(text)
    return 0 if report["analyzer_passed"] == report["cases"] else 1


if __name__ == "__main__":
    sys.exit(main())
