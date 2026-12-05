# Changelog

Notable changes to FLEx. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

No release has been tagged yet; everything below has landed since the initial
public commit.

## [Unreleased]

### Added

- README banner, author list, the method animation and the scaling-results GIF.

### Changed

- λ, α and contrast direction are resolved per model family × domain rather
  than per domain alone. The launcher previously emitted Qwen3's reverse
  direction for granite and Ministral on LiveCodeBench, where both are better
  forward.
- Internal jargon renamed throughout: `cell` → `run` (`make_cells.py` →
  `make_runs.py`, `cells.txt` → `runs.txt`), `verdict` → `feedback`, `twin` →
  `paired`, and the reverse-direction directory suffix `_rev` → `_reverse`.
  Reverse runs produced before this change live under the old suffix.
- Docs trimmed and reordered; REPRODUCE.md now recommends averaging the small
  math evals over 5 or more seeds.

### Removed

- Dead ablation code: the unreachable feedback-answer-style branches and the
  `--verdict_plain_answer` flag the startup banner advertised but that never
  existed, plus a docstring naming variants no longer in the tree.
- Doc references to things the repo does not ship: `maj@k` (no shipped script
  computes it; `summary.json` carries `pass_at_k` only) and
  `livecodebench_v6_150.jsonl`.

### Fixed

- `requirements.txt` pinned `huggingface-hub>=0.35,<1.0` while transformers
  5.12 requires `>=1.5`, so `pip install -r requirements.txt` ended in
  ResolutionImpossible. Pinned to 1.21.0, the published environment's version.
- The Qwen3 YaRN default raised `max_model_len` to a hardcoded 81920 instead of
  native × factor, so an 8-turn math chain overflowed around turn 6. It now
  scales with the factor, reproducing the published 163840 (math) and 81920
  (code). The documented math commands carried the same 81920 defect.
- The IFBench and LiveCodeBench examples in REPRODUCE.md, which used
  hyperparameters and flags never published for those families.
