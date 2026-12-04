"""python3.13 -m gemmaops analyze FILE... [--backend none|transformers|loopback] [--out DIR]
python3.13 -m gemmaops serve [--port 8765] [--backend ...]"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from . import core, diagnosis, report
from .evidence import EvidenceError


def make_backend(kind: str, url: str, label: str):
    if kind == "transformers":
        return diagnosis.TransformersGemma(token=os.environ.get("HF_TOKEN") or None)
    if kind == "loopback":
        return diagnosis.LoopbackServer(url, label)
    return None


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="gemmaops")
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("analyze")
    a.add_argument("files", nargs="+")
    a.add_argument("--out")
    s = sub.add_parser("serve")
    s.add_argument("--port", type=int, default=8765)
    for p in (a, s):
        p.add_argument("--backend", choices=("none", "transformers", "loopback"), default="none")
        p.add_argument("--url", default="http://127.0.0.1:8000")
        p.add_argument("--engine-label", default="openai-compatible loopback server")
    args = ap.parse_args(argv)
    try:
        backend = make_backend(args.backend, args.url, args.engine_label)
        if args.cmd == "serve":
            from .server import serve
            serve(args.port, backend)
            return 0
        result = core.run([(Path(f).name, Path(f).read_bytes()) for f in args.files], backend)
    except (EvidenceError, ValueError, OSError, ImportError) as e:
        print(f"gemmaops: {e}", file=sys.stderr)
        return 2
    text = report.to_markdown(result)
    if args.out:
        out = Path(args.out)
        out.mkdir(parents=True, exist_ok=True)
        (out / "report.md").write_text(text)
        (out / "report.json").write_text(report.to_json(result))
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
