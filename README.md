<img src="media/flex-banner.svg" alt="FLEx — Failure Logit Extrapolation" width="820">

[Zirui Wang](https://zwcolin.github.io)<sup>1,2,†</sup>,
[Shishir G. Patil](https://shishirpatil.github.io)<sup>1</sup>,
[Han Zhang](https://zhhhhahahaha.github.io)<sup>1,3,†</sup>,
[Wen Ye](https://wen-ye-xwz.github.io)<sup>1,4,†</sup>,
[Shixing Yu](https://billysx.github.io)<sup>1,5,†</sup>,
[Jiaxin Ge](https://gejiaxin.org)<sup>1,2,†</sup>,
[Yichuan Wang](https://yichuan-w.github.io)<sup>1,2,†</sup>,
[Junwei Yu](https://yujunwei04.github.io)<sup>2</sup>,
[Tianyi Jin](https://www.linkedin.com/in/chris-jin-680537299/)<sup>2</sup>,
[Qiuyang Mang](https://joyemang33.github.io)<sup>2</sup>,
[Qi Qi](https://qiqi-helloworld.github.io)<sup>1</sup>,
[Vishrav Chaudhary](https://www.linkedin.com/in/vishrav/)<sup>1</sup>,
[Trevor Darrell](https://people.eecs.berkeley.edu/~trevor)<sup>2</sup>,
[Joseph E. Gonzalez](https://joeygonzalez.com)<sup>2</sup>,
[Ankit Ramchandani](https://www.linkedin.com/in/ankitramchandani/)<sup>1</sup>

<sup>1</sup>Meta Superintelligence Labs,
<sup>2</sup>UC Berkeley,
<sup>3</sup>UCLA,
<sup>4</sup>University of Southern California,
<sup>5</sup>Cornell University
<br>
<sup>†</sup>Work done at Meta

[Method](METHOD.md) · [Reproduce](REPRODUCE.md) · [License](LICENSE)

---

<img src="media/FLEx-animated.gif" alt="FLEx: a clean context and a failure-conditioned context are decoded together, their logits contrasted at every token, and each failed attempt is appended to the failure context" width="880">

Reference implementation of **FLEx**, a token-level contrastive-decoding method
for multi-turn revision. At each revision turn the model runs two contexts in
parallel and extrapolates away from the one that has seen its own failures.

- **clean context** `H_c = x` — the problem alone. **Fixed** for the whole run:
  it never accumulates history, so every turn reads as a fresh solve.
- **failure-filled context** `H_f = [x; y⁽¹⁾; f⁽¹⁾; …; y⁽ᵗ⁾; f⁽ᵗ⁾]` — the same
  opener plus every prior attempt and the feedback it earned.

Logits are combined at sampling time:

```
z = (1 + λ)·z_c − λ·z_f        masked to  { v : z_c(v) ≥ log α + max z_c }
```

The mask is the α-plausibility constraint of Li et al. (2023). Both contexts are
in-flight requests inside a *single* vLLM engine, paired by a batch-level
`LogitsProcessor`, so a turn costs one forward pass over two sequences rather
than two separate decodes.

## 📈 Results

<img src="media/flex-scaling.gif" alt="Cumulative solve rate versus k for pass@k, rev@k and FLEx@k across eight models" width="880">

Cumulative solve rate under test-time scaling, averaged over six evaluations in
three reasoning domains. FLEx beats both baselines at every scale, on dense and
MoE Qwen3 alike and on two further model families.

## 🚀 Quick start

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
  --tp 1 --max_model_len 163840 --max_tokens 16384 --rope_scaling_factor 4.0
```

The three arms:

| arm | flag |
|---|---|
| `pass@k` | `--mode pass8` — k independent attempts |
| `rev@k` | `--mode rev8` — sequential revision, no contrast |
| **FLEx** | `--mode flex8` — paired-context contrastive decoding |

`flex8` wires in the contrastive logits processor and the paired scheduler
automatically. A `pass8`/`rev8` baseline on the same numerical substrate takes
`--force_flex_engine`, which appends `_flexeng` — the two engines draw
different samples, so never mix them in one comparison.

See [METHOD.md](METHOD.md) for how it works and [REPRODUCE.md](REPRODUCE.md)
for the per-domain hyperparameters.

## 📦 Environment

`pip install -r requirements.txt`. Python 3.11.

**vLLM is pinned exactly to 0.23.0, not lower-bounded.** Both FLEx components
subclass v1-engine internals with no stability guarantee. A different version
either fails to import or — worse — imports fine and silently stops pairing the
two streams, degrading FLEx into ordinary sampling without raising.
`requirements.txt` lists the four symbols to re-check before moving.

torch/vision/audio come from the cu128 index and must be installed first;
`scripts/launch/activate_env.sh` handles the `LD_LIBRARY_PATH` glue.

## 🗂️ Scope

This repository ships the algorithm, the evaluation runner, and the verifiers.

| | |
|---|---|
| **model families** | Qwen3, granite-3.3, Ministral-3 |
| **evaluations** | AIME25, AIME26, HMMT26, IMO-AnswerBench, IFBench, LiveCodeBench v6 |
| **arms** | `pass@k`, `rev@k`, FLEx |

Analysis scripts, ablations and figure generators are not part of this tree.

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
  launch/     config.sh, activate_env.sh, make_runs.py, submit.sh
METHOD.md     how the method works and why it is wired this way
requirements.txt
```

No data is vendored. `scripts/data_prep/` downloads and normalises the six sets;
IFBench and LiveCodeBench also need their upstream repos cloned, because both
graders are imported by path — `setup_benchmarks.sh` does that and pins them.
Result roots (`results*/`) are not in the repo; they run to several TB.

## 🔧 Portability

Nothing is hardcoded to a particular cluster.

| what | env var | default |
|---|---|---|
| repo root | `FLEX_ROOT` | the git worktree containing the script |
| weights / data / results | `MODELS_DIR`, `DATA_DIR`, `RESULTS_ROOT` | `$FLEX_ROOT/{models,data,results}` |
| HuggingFace cache | `HF_HOME` | `$HOME/.cache/huggingface` |
| IFBench checkout | `IFBENCH_DIR` | `$FLEX_ROOT/IFBench` |
| LiveCodeBench checkout | `LCB_DIR` | `$FLEX_ROOT/LiveCodeBench` |
| Slurm partition / account / QOS | `PARTITION`, `ACCOUNT`, `QOS` | unset — flag omitted |

Scheduler settings are read only by `submit.sh`; unset means the flag is not
passed. `run_eval.py` needs none of them and runs standalone. Override by
exporting, or via a git-ignored `.env` at the repo root.

## ⚖️ License

Apache License 2.0; see [LICENSE](LICENSE).

The evaluation sets and the two graders are not vendored and keep their own
terms: LiveCodeBench is MIT, IFBench is Apache-2.0, and each benchmark's
problems remain under the license of its upstream source.
