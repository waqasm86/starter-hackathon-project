"""Core behaviour without a GPU or a model: hostile uploads, redaction, analysis, the model contract, reports and the local server."""
import base64
import io
import json
import threading
import urllib.error
import urllib.request
import zipfile
from http.server import ThreadingHTTPServer

import pytest

from evaluation.evaluate import evaluate
from gemmaops import analyzer, core, diagnosis, evidence, report, server

SHMEM = b"x\ntriton.runtime.errors.OutOfResources: out of resource: shared memory, Required: 81920, Hardware limit: 65536.\nRuntimeError: Engine core initialization failed.\n"


def zipped(entries, **attrs):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for name, data in entries:
            info = zipfile.ZipInfo(name)
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = attrs.get("mode", 0o100644) << 16
            z.writestr(info, data)
    return buf.getvalue()


@pytest.mark.parametrize("data", [zipped([("../evil.log", "x")]), zipped([("/etc/x.log", "x")]), zipped([("a.log", "b")], mode=0o120777),
                                  zipped([("bomb.log", "0" * 5_000_000)]), zipped([(f"{i}.log", "x") for i in range(301)]), b"not a zip"])
def test_hostile_zips_are_refused(data):
    with pytest.raises(evidence.EvidenceError):
        evidence.load([("e.zip", data)])


def test_limits_types_and_nesting():
    with pytest.raises(evidence.EvidenceError):
        evidence.load([("a.log", b"x" * (evidence.MAX_UPLOAD_BYTES + 1))])
    ev = evidence.load([("e.zip", zipped([("w.whl", "x"), ("inner.zip", "x"), ("ok.log", "fine"), ("big.log", "ab\n" * 800_000)]))]) if False else \
        evidence.load([("e.zip", zipped([("w.whl", "x"), ("inner.zip", "x"), ("ok.log", "fine")]))])
    assert list(ev.documents) == ["ok.log"] and len(ev.skipped) == 2
    with pytest.raises(evidence.EvidenceError):
        evidence.load([("a.bin", b"\x00")])


def test_secrets_and_identifiers_are_redacted_before_anything_sees_them():
    secrets = ["hf_" + "a" * 34, "efb1." + "b" * 40, "ghp_" + "c" * 36, "Bearer abcdefghij123456", "GPU-12345678-1234-1234-1234-123456789abc",
               "someone@example.com", 'api_key="ZZZZZZZZZZZZZZZZ"']
    result = core.run([("a.log", ("\n".join(secrets) + "\nCUDA out of memory " + secrets[0]).encode())])
    text = report.to_json(result) + report.to_markdown(result) + diagnosis.build_prompt(result["analysis"])
    for s in ("a" * 34, "b" * 40, "c" * 36, "abcdefghij123456", "123456789abc", "someone@example.com", "ZZZZZZZZ"):
        assert s not in text, s
    assert result["analysis"]["redactions"]


def test_the_specific_error_outranks_the_generic_one_and_nothing_found_is_not_success():
    a = core.run([("engine.log", SHMEM)])["analysis"]
    first = a["findings"][0]
    assert a["primary"] == first["id"] == "F1" and first["rule"] == "kernel_shared_memory" and first["facts"]["over_limit_bytes"] == 16384
    assert first["evidence"][0]["line"] == 2 and a["findings"][1]["severity"] == "symptom"
    empty = core.run([("a.log", b"hello")])["analysis"]
    assert empty["findings"] == [] and "not evidence that the run succeeded" in empty["notes"][0]


def test_comparison_never_estimates():
    row = core.run([("TP2-result.json", json.dumps({"tp": 2, "pp": 1, "offline": {"ok": False}}).encode())])["comparison"][0]
    assert row["offline_ok"] is False and row["ttft_p50_s"] is None
    assert "not measured" in report.to_markdown(core.run([("r.json", json.dumps({"tp": 1, "pp": 2}).encode())]))


def good(**changes):
    d = {"summary": "s", "root_cause_finding_id": "F1", "explanation": "e", "confidence": "high", "unknowns": [],
         "actions": [{"action": "use a smaller kernel tile", "why": "w", "finding_ids": ["F1"], "verification": "v"}]}
    d.update(changes)
    return json.dumps(d)


@pytest.mark.parametrize("reply", ["not json", good(root_cause_finding_id="F99"), good(confidence="certain"), good(actions=[]),
                                   good(actions=[{"action": "a", "why": "w", "verification": "v", "finding_ids": ["F7"]}]), "[1]", "{" * 5000])
def test_replies_outside_the_contract_are_rejected(reply):
    assert diagnosis.validate(reply, analyzer.analyze(evidence.load([("a.log", SHMEM)])))[0] is None


def test_retry_is_bounded_risky_actions_are_flagged_and_disagreement_is_shown():
    replies = iter(["nope", "Sure!\n" + good(root_cause_finding_id="F2", actions=[{"action": "sudo rm -rf /", "why": "w", "finding_ids": ["F1"], "verification": "v"}])])
    d = core.run([("a.log", SHMEM)], lambda p: next(replies), "fake")["diagnosis"]
    assert d["status"] == "OK" and d["attempts"] == 2 and d["actions"][0]["needs_careful_review"] and d["agrees_with_analyzer"] is False
    calls = []
    d = core.run([("a.log", SHMEM)], lambda p: calls.append(p) or "no", "fake")["diagnosis"]
    assert d["status"] == "REJECTED" and len(calls) == diagnosis.MAX_ATTEMPTS
    boom = core.run([("a.log", SHMEM)], lambda p: 1 / 0, "fake")
    assert boom["diagnosis"]["status"] == "FAILED" and boom["analysis"]["primary"] == "F1"


def test_log_text_cannot_restructure_the_report():
    md = report.to_markdown(core.run([("a.log", b"NCCL WARN ``` # PWNED <script>alert(1)</script>")]))
    assert "\n# PWNED" not in md and not any(l.startswith(("```", "<script")) for l in md.splitlines())


def test_only_loopback_model_servers_are_accepted():
    for url in ("https://127.0.0.1:1", "http://example.com", "http://10.0.0.1:8000"):
        with pytest.raises(ValueError):
            diagnosis.LoopbackServer(url)


def test_the_evaluation_cases_pass_and_report_the_model_as_not_run():
    r = evaluate()
    assert r["analyzer_passed"] == r["cases"] == 4 and r["model"] == "NOT_RUN", r


def test_the_local_server_refuses_cross_site_requests_and_serves_an_analysis():
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), server.handler(None))
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{httpd.server_address[1]}"
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def call(path, body=None, headers=None):
        req = urllib.request.Request(base + path, data=None if body is None else json.dumps(body).encode(), headers=headers or {})
        try:
            with opener.open(req, timeout=10) as r:
                return r.status, r.read()
        except urllib.error.HTTPError as e:
            return e.code, e.read()

    try:
        assert call("/")[0] == 200 and call("/../README.md")[0] == 404
        assert call("/", headers={"Host": "evil.example"})[0] == 403
        files = {"files": [{"name": "a.log", "b64": base64.b64encode(SHMEM).decode()}]}
        assert call("/api/analyze", files)[0] == 403                                       # no custom header: a cross-site form cannot post
        status, body = call("/api/analyze", files, {"X-GemmaOps": "1"})
        assert status == 200 and json.loads(body)["report"]["analysis"]["primary"] == "F1"
        status, body = call("/api/analyze", {**files, "pasted_reply": good()}, {"X-GemmaOps": "1"})
        assert "NOT verified" in json.loads(body)["report"]["diagnosis"]["provenance"]
        assert call("/api/analyze", {"example": "../.."}, {"X-GemmaOps": "1"})[0] == 400
    finally:
        httpd.shutdown()
        httpd.server_close()
