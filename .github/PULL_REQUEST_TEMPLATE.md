## What changed and why

<!-- CONTRIBUTING.md asks for an issue first for anything beyond a typo or a
     clear bug; link it here. -->

## How it was tested

<!-- The checks under "Pull requests" in CONTRIBUTING.md. Decoding changes
     (run_eval.py, flex_scheduler.py, flex_logits_processor.py) need a GPU;
     "not run" is an acceptable answer for those. For any evaluation you did
     run: the exact run_eval.py invocation, the run directory it produced, and
     the vLLM and torch versions. -->

## Effect on published results

- [ ] Generated output is unchanged (docs, tooling, refactor).
- [ ] Generated output changes, and the new knob encodes into `mode_dir()` and
      `run_signature()` in `scripts/core/naming.py`, defaulting to the
      published behaviour — see the naming invariant in `CONTRIBUTING.md`.
- [ ] A number or command documented in `README.md` / `REPRODUCE.md` /
      `METHOD.md` changes, and is updated in this PR.

## CLA

- [ ] I have signed the Meta CLA: https://code.facebook.com/cla
