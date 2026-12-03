# FLEx — Failure Logit Extrapolation

Reference implementation of **FLEx**, a token-level contrastive-decoding method
for multi-turn revision. At each revision turn the model runs two contexts in
parallel and extrapolates away from the one that has seen its own failures.

- **clean context** `H_c = x` — the problem alone. **Fixed** for the whole run:
  it never accumulates history, so every turn reads as a fresh solve.
- **failure-filled context** `H_f = [x; y⁽¹⁾; f⁽¹⁾; …; y⁽ᵗ⁾; f⁽ᵗ⁾]` — the same
  opener plus every prior attempt and the verdict it earned.

Logits are combined at sampling time:

```
z = (1 + λ)·z_c − λ·z_f        masked to  { v : z_c(v) ≥ log α + max z_c }
```

The mask is the α-plausibility constraint of Li et al. (2023). Both contexts are
in-flight requests inside a *single* vLLM engine, paired by a batch-level
`LogitsProcessor`, so a turn costs one forward pass over two sequences rather
than two separate decodes.

## Scope

This repository ships the algorithm, the evaluation runner, and the verifiers.

| | |
|---|---|
| **model families** | Qwen3, granite-3.3, Ministral-3 |
| **evaluations** | AIME25, AIME26, HMMT26, IMO-AnswerBench, IFBench, LiveCodeBench v6 |
| **arms** | `pass@k`, `rev@k`, FLEx |

Analysis scripts, ablations, figure generators and the project's writeups are
**not** part of the published tree. They are preserved under `archive/` for
provenance — see `archive/README.md`. Nothing there is maintained or ported.

```
scripts/
  core/       the algorithm and the runner
                run_eval.py                 single-job runner for all three arms
                flex_logits_processor.py    the contrastive combine
                flex_scheduler.py           paired-request scheduler
                flex_config.py              FlexConfig (λ, α, direction, history)
                naming.py                   result-directory naming, one source of truth
                paths.py                    env-driven path resolution
              verifiers
                verify_pool.py / safe_verify.py        math
                lcb_verify.py / verify_pool_lcb.py     code
                ifbench_verify.py / verify_pool_ifbench.py   instruction following
  data_prep/  download + normalise the six evaluation sets
  launch/     config.sh, activate_env.sh, make_cells.py, submit.sh
METHOD.md     how the method works and why it is wired this way
requirements.txt
```

No third-party data is vendored. The evaluation sets are downloaded and
normalised by `scripts/data_prep/`; `data/` is created on first build. IFBench
and LiveCodeBench additionally need their upstream repos cloned, because both
graders are imported by path — `setup_benchmarks.sh` does that and pins them.

Result roots (`results*/`) are not in the repo — they run to several TB.

## Portability

Nothing is hardcoded to a particular cluster.

| what | env var | default |
|---|---|---|
| repo root | `FLEX_ROOT` | the git worktree containing the script |
| weights / data / results | `MODELS_DIR`, `DATA_DIR`, `RESULTS_ROOT` | `$FLEX_ROOT/{models,data,results}` |
| HuggingFace cache | `HF_HOME` | `$HOME/.cache/huggingface` |
| IFBench checkout | `IFBENCH_DIR` | `$FLEX_ROOT/IFBench` |
| LiveCodeBench checkout | `LCB_DIR` | `$FLEX_ROOT/LiveCodeBench` |
| Slurm partition / account / QOS | `PARTITION`, `ACCOUNT`, `QOS` | unset — flag omitted |

Scheduler settings are only read by `submit.sh`, and an unset one means the
flag is simply not passed, which is correct on clusters that have no
partitions, no accounting, or no QOS tiers. `run_eval.py` itself needs none of
them and runs standalone.

Shell launchers `source scripts/launch/config.sh`; Python reads the same names
through `scripts/core/paths.py`. Override by exporting, or via a `.env` at the
repo root (git-ignored).

## Quick start

```bash
pip install -r requirements.txt           # see the vLLM pin note inside
export MODELS_DIR=/path/to/weights
source scripts/launch/activate_env.sh

python scripts/data_prep/build_evals.py       # math sets
bash   scripts/data_prep/setup_benchmarks.sh  # clone IFBench + LiveCodeBench
python scripts/data_prep/prep_ifbench.py      # IFBench
python scripts/data_prep/build_lcb_v6.py      # LiveCodeBench v6 (1055)

# FLEx on AIME25 with the math defaults (λ=0.8, α=1e-3)
python scripts/core/run_eval.py \
  --model "$MODELS_DIR/Qwen3-8B" --model_name Qwen3-8B \
  --eval aime25 --temp 0.7 --k 8 --seed 42 --mode flex8 \
  --flex_lambda 0.8 --flex_alpha 0.001 \
  --tp 1 --max_model_len 81920 --max_tokens 16384 --rope_scaling_factor 4.0
```

The three arms:

| arm | flag |
|---|---|
| `pass@k` | `--mode pass8` — k independent attempts |
| `rev@k` | `--mode rev8` — sequential revision, no contrast |
| **FLEx** | `--mode flex8` — twin-context contrastive decoding |

`flex8` wires in the contrastive logits processor and the twin scheduler
automatically. A `pass8`/`rev8` baseline that should sit on the same numerical
substrate takes `--force_flex_engine`, which appends `_flexeng` to the cell
name — the two engines differ by several points on `maj@k`, so a comparison
must not mix them.

See [METHOD.md](METHOD.md) for how it works, and [REPRODUCE.md](REPRODUCE.md)
for the per-domain hyperparameters.

## Gotchas that cost real time

- **Baselines must be engine-matched.** Default-engine and FLEx-engine
  baselines differ by several points on `maj@k`. Never compare across the two.
- **Shard directories infix, not suffix.** `naming.py` places `_shard<i>of<n>`
  *before* trailing flags like `_flexeng`. Appending it to the full cell name
  yields a path that never matches, silently disabling resume.
- **LiveCodeBench has two prompt eras.** `LCB_USER_SUFFIX` changes generation,
  not just parsing, so results produced before and after it are not comparable.

## Environment

`pip install -r requirements.txt`. Python 3.11.

**vLLM is pinned exactly to 0.23.0, not lower-bounded.** Both FLEx components
subclass v1-engine internals that carry no stability guarantee — the
`LogitsProcessor` interface and the scheduler's `next_decode_eligible_step`
gating. A different version will either fail to import or, worse, import fine
and silently stop pairing the two streams, which degrades FLEx into ordinary
sampling without raising. `requirements.txt` lists the four symbols to re-check
if you need to move.

torch/vision/audio come from the cu128 index and should be installed first;
`scripts/launch/activate_env.sh` handles the `LD_LIBRARY_PATH` glue.

## License

Apache License 2.0; see [LICENSE](LICENSE).

The evaluation sets and the two graders are not vendored and keep their own
terms: LiveCodeBench is MIT, IFBench is Apache-2.0, and each benchmark's
problems remain under the license of its upstream source.
