# Devpost draft (NOT SUBMITTED)

Fill the bracketed items; do not submit until [SUBMISSION_CHECKLIST](SUBMISSION_CHECKLIST.md) is complete.

**Title:** Enigma GemmaOps
**Elevator pitch:** GemmaOps helps people running open models on small GPUs find out why a run failed: facts computed from their logs, explained by Gemma with citations.
**Challenge opt-in:** Build with Gemma · **Session:** B (virtual)
**Repository:** https://github.com/waqasm86/starter-hackathon-project
**Video:** [OWNER: YouTube URL, 3 minutes or less]
**Kaggle Writeup:** [OWNER: URL]

## Inspiration
A Gemma 3 1B run on two T4 GPUs failed with a generic engine error although communication and video memory were fine. The real cause, one kernel needing 81,920 bytes of 65,536 bytes of shared memory, was far up the log.

## What it does
Imports logs or a small evidence ZIP safely, redacts secrets, computes findings with file and line citations, compares parallel layouts using measured values only, asks Gemma to explain with checked citations, and exports a report.

## How we built it
Python 3.13 standard library, a small local web interface, and Gemma 3 1B IT through PyTorch Transformers (or any local OpenAI-compatible Gemma server).

## Challenges
Keeping the model honest: it only sees computed findings, must cite them, and invalid replies are rejected.

## Accomplishments
[OWNER: after the GPU run, state the measured Gemma results from evaluation/results-gemma.json, including failures.]

## What we learned
A passing transport check and free video memory say nothing about per-kernel limits.

## What's next
More failure rules from real runs; more evaluation cases written by someone other than the rule author.

**Built with:** python, gemma, pytorch, transformers, javascript
