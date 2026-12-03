# Contributing

This is research code released alongside a paper. It is maintained on a
best-effort basis: the priority is that the published results stay
reproducible, so changes that would alter generated output are weighed against
that.

## Issues

Useful things to report:

- a documented command that does not run, or produces a different cell name
  than `REPRODUCE.md` says it should
- numbers that differ from the paper by more than the noise floor (see the
  reproducibility caveats in `REPRODUCE.md` — vLLM is not bit-reproducible
  run-to-run, and the small math evals carry ~3 pp per problem)
- a model family that fails to load or renders its chat template incorrectly

Please include the exact `run_eval.py` invocation, the resulting cell
directory name, and the vLLM and torch versions.

## Pull requests

1. Open an issue first for anything beyond a typo or a clear bug.
2. Keep changes to `scripts/core/` minimal and explain the effect on generated
   output. Anything that changes what the model emits must also change the
   directory name — see below.
3. Verify before submitting:
   ```bash
   python -m py_compile $(git ls-files '*.py')
   bash -n scripts/launch/*.sh
   python scripts/core/run_eval.py --help
   ```

### The naming invariant

`scripts/core/naming.py` is the single source of truth for result directory
names, and it carries one rule:

> Any knob that changes the produced accuracies MUST appear in the directory
> suffix.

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
