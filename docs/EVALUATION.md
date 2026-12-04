# Evaluation

| Layer | Measure | Result (2026-12-04) |
|---|---|---|
| Analyzer on 4 cases from real runs | primary rule, required/forbidden findings, facts | 4/4 ([results](../evaluation/results-analyzer.json)) |
| Safety and contract tests (`pytest`) | hostile ZIPs, redaction, contract rejection, bounded retry, local server | 22 passed |
| Gemma replies | contract validity, attempts, agreement with expected primary, risky actions | **NOT_RUN** |

The cases and the rules were written together: 4/4 is a regression check, not evidence that the analyzer generalises. Four cases are far too few
to estimate accuracy. Agreement between Gemma and the analyzer would not show that Gemma's actions are right; read them.

To produce the model numbers: run the demo notebook on a GPU, or `python3.13 evaluation/evaluate.py --backend transformers --out evaluation/results-gemma.json`,
and commit the output unchanged, including rejected replies.
