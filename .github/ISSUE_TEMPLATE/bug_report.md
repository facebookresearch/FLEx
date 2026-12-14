---
name: Bug report
about: A documented command that fails, a wrong run name, a model that will not load, or numbers that do not reproduce
title: "[bug] "
labels: bug
---

## What happened

<!-- One or two lines, and what you expected instead. -->

## Exact invocation

```bash
python scripts/core/run_eval.py ...
```

<!-- Paste it in full: mode, model and eval all come from this line. -->

## Run directory produced

<!-- Last path segment under results/<model>/<eval>/temp<T>/, e.g.
     flex8_lam0.8_alpha0.001_mt16384_yarn4 — or attach the config.json written
     next to summary.json, which carries the full run signature.
     For a numbers mismatch, the baseline run too, and whether it sat on the
     same engine (`--force_flex_engine`, `_flexeng`). -->

## Versions

```
vllm:
torch:
```

<!-- python -c "import vllm, torch; print(vllm.__version__, torch.__version__)"
     vLLM must be exactly 0.23.0 — see the pin note in requirements.txt. -->

## Error or log

<!-- Traceback, or the tail of the run log. For a numbers mismatch: what you
     got, what you expected, and over how many seeds — the math evals are
     small enough that one problem is ~3 pp, so average over 5 or more first.
     Include the run directory name; it encodes every knob that moves a score
     (see REPRODUCE.md section 3). -->
