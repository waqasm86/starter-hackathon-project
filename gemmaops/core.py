"""One pipeline for the command line, the web interface and the notebook: import -> analyze -> (optional) Gemma -> report."""
from __future__ import annotations

from typing import Any, Callable

from . import analyzer, diagnosis, evidence


def run(files: list[tuple[str, bytes]], generate: Callable[[str], str] | None = None, provenance: str | None = None) -> dict[str, Any]:
    ev = evidence.load(files)
    analysis = analyzer.analyze(ev)
    result: dict[str, Any] = {"analysis": analysis, "comparison": analyzer.compare_modes(ev), "diagnosis": None}
    if generate is not None:
        try:
            result["diagnosis"] = diagnosis.diagnose(analysis, generate, provenance or getattr(generate, "provenance", "unspecified"))
        except Exception as e:                                       # noqa: BLE001 - a model failure never hides the computed findings
            result["diagnosis"] = {"status": "FAILED", "reason": f"model backend error: {type(e).__name__}", "provenance": provenance}
    return result
