# Security Policy

This repository is a tokenizer-training pipeline (data gathering, BPE
training, evaluation). It has no network-facing service and no user-input
execution surface beyond running the scripts you choose to run.

## Reporting a vulnerability

If you find a security issue (e.g. unsafe deserialization of an input file,
a path-traversal in a gather/report script, a dependency with a known CVE
that affects this codebase), please open a private report:

- GitHub: use the repository's "Report a vulnerability" (Security tab).

Please do not open a public issue for suspected vulnerabilities until
there has been time to assess and, if needed, patch them.

## Scope notes

- `dictionary_out/*.json` and `dictionary_out/hf_*/tokenizer.json` are
  build artifacts (vocab/merges/metrics) intended for public reuse.
- Gather scripts (`gather_corpus_big.py`, `corpus_sample.py`) fetch
  third-party datasets via the Hugging Face Hub; a compromised or
  malicious dataset entry is a supply-chain risk inherent to that
  ecosystem, not specific to this codebase. `HF_TOKEN` (required for the
  gated `bigcode/the-stack-dedup` dataset) should be kept out of version
  control — it is read from the environment only, never written to
  tracked files.
