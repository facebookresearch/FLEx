# Contributing

This is research code released alongside a paper. It is maintained on a
best-effort basis: the priority is that the published results stay
reproducible, so changes that would alter generated output are weighed against
that.

## Issues

Useful things to report:

- a documented command that does not run, or produces a different run name
  than `REPRODUCE.md` says it should
- numbers that differ from the published results by more than the noise floor
  — vLLM does not sample identically run-to-run, and one problem is ~3 pp on
  the small math evals, so average over seeds first (`REPRODUCE.md` section 4)
- a model family that fails to load or renders its chat template incorrectly

Please include the exact `run_eval.py` invocation, the resulting run
directory name, and the vLLM and torch versions.

## Pull requests

1. Open an issue first for anything beyond a typo or a clear bug.
2. Keep changes to `scripts/core/` minimal and explain the effect on generated
   output. Anything that changes what the model emits must also change the
   directory name — see below.
3. New files carry the same four-line copyright header as every existing
   source file.
4. Verify before submitting:
   ```bash
   python -m py_compile $(git ls-files '*.py')
   bash -n scripts/launch/*.sh
   python scripts/core/run_eval.py --help
   ```
5. Complete the CLA below — we cannot merge without it.

### The naming invariant

`scripts/core/naming.py` is the single source of truth for result directory
names, and it carries one rule:

> Every knob that changes the produced accuracies MUST appear in the directory
> suffix built here.

If a new flag changes generation but not the name, two incompatible runs write
to the same directory and the second silently overwrites the first. Add the
flag to both `mode_dir()` and `run_signature()`, and make it encode only when
it deviates from its default so existing directory names do not move.

New flags should default to the behaviour that reproduces the published runs.

## Scope

The repository ships the algorithm, the evaluation runner, and the verifiers,
for three model families and six evaluations. Analysis scripts, ablations and
figure generation are not part of it. Contributions that extend the method to
new models or benchmarks are welcome; large additions of analysis tooling are
probably better off as a separate project.

## Contributor License Agreement ("CLA")

In order to accept your pull request, we need you to submit a CLA. You only
need to do this once to work on any of Meta's open source projects.

Complete your CLA here: <https://code.facebook.com/cla>

## License

By contributing to FLEx, you agree that your contributions will be licensed
under the Apache License 2.0, as found in the `LICENSE` file in the root of
this repository.
