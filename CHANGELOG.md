# Changelog

Notable changes to FLEx. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [0.1.0] — initial public release

First public release: the FLEx algorithm, the evaluation runner, and the
verifiers for all six evaluations.

### Added

- **FLEx** — token-level contrastive decoding over a paired clean and
  failure-filled context (`--mode flex8`), implemented as a vLLM
  `LogitsProcessor` plus a scheduler subclass that keeps the two streams at
  the same decode position. See [METHOD.md](METHOD.md).
- The `pass@k` and `rev@k` baselines (`--mode pass8` / `rev8`), with
  `--force_flex_engine` so a baseline can sit on the same numerical substrate.
- Six evaluations — AIME25, AIME26, HMMT26, IMO-AnswerBench, IFBench and
  LiveCodeBench v6 — with their verifiers and per-domain feedback.
- Hyperparameters resolved per model family × domain for Qwen3, granite-3.3
  and Ministral-3 (`scripts/launch/make_runs.py`).
- Data preparation for all six sets; nothing is vendored.
- History truncation for long chains (`--flex_history` / `--rev_history`),
  which doubles as the K ablation.

### Known limitations

- `vllm` is pinned exactly to `0.23.0`. Both FLEx components subclass v1-engine
  internals with no stability guarantee, and a version bump does not fail
  cleanly — see the note in `requirements.txt`.
- Grading LiveCodeBench executes model-generated Python as the invoking user.
  It is not sandboxed; run it in a container or a throwaway VM.
- `--top_p`, `--top_k`, `--min_p` and `--repetition_penalty` are not applied on
  FLEx-contrasted tokens and are rejected for `--mode flex8`. The published
  runs leave all four disabled.
