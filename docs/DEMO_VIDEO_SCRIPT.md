# Demo video script (180 seconds or less; not recorded)

Record only what really happens. If Gemma rejects a reply or disagrees, show it or say so.

| Time | Screen | Say |
|---|---|---|
| 0:00–0:20 | the generic engine error line | "My Gemma run on two free GPUs died with this. It tells me nothing." |
| 0:20–0:40 | title, home page | "GemmaOps computes the facts from the logs, then Gemma explains them and has to cite them." |
| 0:40–1:15 | analyze the shared-memory example | primary finding 81920 over 65536; generic line marked as symptom; NCCL passed |
| 1:15–1:55 | Gemma explanation (real run) | citations, actions with verification, confidence, unknowns, agreement flag |
| 1:55–2:15 | float16 and TP2×PP2 examples | "Some failures are deliberate refusals, and the tool says which." |
| 2:15–2:40 | upload a file with a fake token; export report | redaction; Markdown export; nothing is executed |
| 2:40–3:00 | evaluation table and limits | what was measured, what was not, repository link |

Use a made-up token for the redaction shot. Keep the browser free of other tabs and notifications.
