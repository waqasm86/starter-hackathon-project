# Enigma GemmaOps

**GemmaOps helps people running open models on small GPUs find out why a run failed, by computing the facts from their logs and letting Gemma explain them with citations.**

Built for *Build with Gemma: 305 CodeFest, December 2026* (Session B, virtual), in a fork of the Hack University starter. The original starter README is kept in [docs/STARTER_TEMPLATE_README.md](docs/STARTER_TEMPLATE_README.md).

> **Status (2026-12-04).** The importer, analyzer, contract checks, web interface and reports work and are tested without a GPU.
> **No Gemma reply has been produced by this project yet**: that needs a GPU session with access to the gated model (see [the demo notebook](gemmaops_codefest_2026_demo.ipynb)).

## Inspiration

A Gemma 3 1B run on two free Tesla T4 GPUs ended with `Engine core initialization failed`. The GPUs could talk to each other, there was plenty of video memory, and that last line said nothing. The cause was thousands of lines earlier: one attention kernel needed 81,920 bytes of on-chip shared memory and the chip has 65,536. A model asked to guess from the tail of the log would likely have suggested lowering memory settings, which cannot help.

## What it does

You bring logs, JSON results or a small evidence ZIP → GemmaOps redacts secrets, finds the specific errors, ranks them above generic symptoms and compares parallel layouts using only measured values → Gemma explains the primary finding and proposes next steps that must cite finding ids → you export a Markdown or JSON report. Nothing a model writes is ever executed.

| Case from real runs (`examples/`) | What the analyzer reports |
|---|---|
| Gemma 3 1B on a T4, float32 | kernel shared memory 81920 > 65536; the generic engine error is marked a symptom; the passing NCCL check rules out transport |
| Same model, float16 | the engine's deliberate numerical-stability refusal |
| TP=2 combined with PP=2 on two GPUs | refused: needs four GPUs, and the SDK limit is two workers |
| Qwen2.5-0.5B end-to-end run (**not Gemma**) | five of five jobs succeeded and were read back |

## Run it

Python 3.13, no third-party packages for the core:

```bash
python3.13 -m gemmaops serve                      # http://127.0.0.1:8765
python3.13 -m gemmaops analyze examples/gemma3-sm75-shared-memory/*
python3.13 -m pytest                              # tests (pytest only)
python3.13 evaluation/evaluate.py
```

Ask Gemma (needs accepted access to [google/gemma-3-1b-it](https://huggingface.co/google/gemma-3-1b-it), plus `torch` and `transformers`):

```bash
HF_TOKEN=...  python3.13 -m gemmaops serve --backend transformers       # PyTorch SDPA fallback
python3.13 -m gemmaops serve --backend loopback --url http://127.0.0.1:8000 --engine-label "Stokastisk server"
```

Without a model, copy the prompt from the page, run it on your own Gemma and paste the reply: it is checked against the same contract and labelled unverified.

## How Gemma is used

`google/gemma-3-1b-it` receives the computed findings (not raw logs) and must return JSON with a summary, the finding it considers the root cause, an explanation, one to four cited actions with a way to verify each, a confidence and what is unknown. Replies citing a finding that does not exist, or breaking the contract, are rejected and retried at most twice. The report shows whether Gemma agrees with the analyzer.

## How we built it

Python 3.13 standard library (import, analysis, local server), plain HTML/CSS/JavaScript (interface), PyTorch + Transformers (optional Gemma backend). See [ARCHITECTURE](docs/ARCHITECTURE.md), [EVALUATION](docs/EVALUATION.md) and [DEPENDENCIES_AND_DISCLOSURE](docs/DEPENDENCIES_AND_DISCLOSURE.md).

## Challenges

The failure that motivated the project: the specific error and the generic one sit far apart. The analyzer therefore ranks specific rules above symptoms and records when a passing check excludes a whole class of causes.

## Limits

A fixed set of rules: an unknown failure yields "no known pattern", which is not success. A 1B model can explain badly; that is why facts and citations are checked outside it. The web interface is local, single-user.

## What's next

Run the Gemma evaluation on a T4, add rules from new real failures, and try the repaired attention kernel (an experimental change in a separate project) on real hardware before claiming anything about it.
