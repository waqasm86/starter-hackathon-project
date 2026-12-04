# Architecture

```
files / ZIP ──> evidence.py ──> analyzer.py ──> diagnosis.py ──> report.py
 (untrusted)    limits,          rules, facts,    prompt, Gemma    Markdown / JSON
                redaction        citations        backend, contract
                                   └──────────── core.run() used by CLI, web server and notebook
```

| Module | Responsibility | Trust decision |
|---|---|---|
| `evidence` | read logs/JSON/ZIP in memory | refuses traversal, links, encryption, bombs and oversize input; redacts secrets, GPU ids and e-mail addresses first |
| `analyzer` | findings with file/line citations; layout comparison | the only source of facts |
| `diagnosis` | prompt, backends, output contract | log excerpts are marked as data; replies are validated; risky wording is flagged; nothing is executed |
| `server` | local web interface | 127.0.0.1 only, Host check, custom header for POST, strict CSP, stateless, no request logging |

**Model backends.** `transformers`: PyTorch Transformers with SDPA attention, an independent fallback that is **not** Stokastisk or vLLM and says so
in every report. `loopback`: any OpenAI-compatible server on the same machine that reports a Gemma model; the engine name is what the operator
declares. `pasted`: text the user brings, labelled unverified.

**Not implemented.** There is no transport from this app to the Enigma console or to Firestore. Enigma and Stokastisk are separate earlier
projects; using a Stokastisk server through the loopback backend is the only integration point, and it has not been run with Gemma.

**Redaction is pattern based.** It lowers risk; it does not make arbitrary logs safe to publish.
