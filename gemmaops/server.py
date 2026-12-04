"""Local web interface. Binds to 127.0.0.1 only, keeps nothing, writes nothing. A custom request header and a Host check keep other web
pages in the same browser from using it."""
from __future__ import annotations

import base64
import binascii
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from . import core, diagnosis, report
from .evidence import MAX_UPLOAD_BYTES, EvidenceError

ROOT = Path(__file__).resolve().parent
EXAMPLES = ROOT.parent / "examples"
STATIC = {"/": ("index.html", "text/html"), "/app.js": ("app.js", "text/javascript"), "/style.css": ("style.css", "text/css")}
MAX_BODY = MAX_UPLOAD_BYTES * 4 // 3 + 100_000


def examples() -> dict[str, list[tuple[str, bytes]]]:
    return {d.name: [(f.name, f.read_bytes()) for f in sorted(d.iterdir()) if f.is_file()] for d in sorted(EXAMPLES.iterdir()) if d.is_dir()}


def handler(backend):
    class Handler(BaseHTTPRequestHandler):
        server_version, sys_version = "gemmaops", ""

        def log_message(self, *args):                                 # request bodies and names are never logged
            pass

        def _send(self, code: int, body: bytes, ctype: str):
            self.send_response(code)
            for k, v in (("Content-Type", f"{ctype}; charset=utf-8"), ("Content-Length", str(len(body))), ("Cache-Control", "no-store"),
                         ("X-Content-Type-Options", "nosniff"), ("Referrer-Policy", "no-referrer"),
                         ("Content-Security-Policy", "default-src 'self'; frame-ancestors 'none'; base-uri 'none'; form-action 'none'")):
                self.send_header(k, v)
            self.end_headers()
            self.wfile.write(body)

        def _json(self, code: int, data):
            self._send(code, json.dumps(data, default=str).encode(), "application/json")

        def _local(self) -> bool:
            port = self.server.server_address[1]
            return self.headers.get("Host") in (f"127.0.0.1:{port}", f"localhost:{port}")

        def do_GET(self):
            if not self._local():
                return self._json(403, {"error": "local requests only"})
            if self.path in STATIC:
                name, ctype = STATIC[self.path]
                return self._send(200, (ROOT / "web" / name).read_bytes(), ctype)
            if self.path == "/favicon.ico":
                return self._send(204, b"", "image/x-icon")
            if self.path == "/api/status":
                return self._json(200, {"model_backend": getattr(backend, "provenance", None), "examples": sorted(examples())})
            return self._json(404, {"error": "not found"})

        def do_POST(self):
            if not self._local() or self.headers.get("X-GemmaOps") != "1":
                return self._json(403, {"error": "local requests only"})
            try:
                length = int(self.headers.get("Content-Length", "-1"))
            except ValueError:
                length = -1
            if not 0 < length <= MAX_BODY:
                return self._json(413, {"error": "request too large or without a length"})
            try:
                req = json.loads(self.rfile.read(length))
                if "example" in req:
                    files = examples()[req["example"]]
                else:
                    files = [(str(f["name"]), base64.b64decode(f["b64"], validate=True)) for f in req["files"]]
                use_model = backend if req.get("use_model") else None
                result = core.run(files, use_model)
                if isinstance(req.get("pasted_reply"), str) and req["pasted_reply"].strip():
                    checked, errors = diagnosis.validate(req["pasted_reply"], result["analysis"])
                    provenance = "reply pasted by the user; model and engine are NOT verified"
                    result["diagnosis"] = ({"status": "OK", "provenance": provenance, **checked} if checked
                                           else {"status": "REJECTED", "provenance": provenance, "reason": "; ".join(errors)})
            except EvidenceError as e:
                return self._json(400, {"error": str(e)})
            except (ValueError, KeyError, TypeError, binascii.Error, RecursionError):
                return self._json(400, {"error": "malformed request"})
            if self.path != "/api/analyze":
                return self._json(404, {"error": "not found"})
            return self._json(200, {"report": result, "markdown": report.to_markdown(result), "prompt": diagnosis.build_prompt(result["analysis"])})

    return Handler


def serve(port: int, backend=None) -> None:
    httpd = ThreadingHTTPServer(("127.0.0.1", port), handler(backend))
    print(f"GemmaOps on http://127.0.0.1:{httpd.server_address[1]}  (model backend: {getattr(backend, 'provenance', 'none')})", flush=True)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close()
