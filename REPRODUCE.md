# Running the evaluations

Three arms — `pass@k`, `rev@k`, FLEx — across three model families and six
evaluations, all through `scripts/core/run_eval.py`.

See [METHOD.md](METHOD.md) for what the method does; this file is the operational
guide.

## 0. Setup

```bash
pip install -r requirements.txt       # vLLM is pinned exactly; see the note there
export FLEX_ROOT=/path/to/this/checkout
export MODELS_DIR=/path/to/weights
# scheduler settings are only needed by submit.sh; see section 6
source scripts/launch/activate_env.sh
```

**No evaluation data is vendored in this repository.** Build each set from its
upstream source:

```bash
# math — self-contained: downloads and normalises in one step
python scripts/data_prep/build_evals.py

# IFBench and LiveCodeBench need their upstream repos on disk first, because
# both graders are imported by path rather than pip-installed
bash   scripts/data_prep/setup_benchmarks.sh
python scripts/data_prep/prep_ifbench.py        # -> data/ifbench_test.jsonl
python scripts/data_prep/build_lcb_v6.py        # -> data/livecodebench_v6_1055.jsonl
```

| set | problems from | grader from |
|---|---|---|
| AIME 2025 | `math-ai/aime25` | `math_verify` (pip) |
| AIME 2026 | `math-ai/aime26` | `math_verify` |
| HMMT Feb 2026 | `MathArena/hmmt_feb_2026` | `math_verify` |
| IMO-AnswerBench | `google-deepmind/superhuman` → `imobench/answerbench_v2.csv` | `math_verify` |
| IFBench | the **`IFBench` clone** (`data/IFBench_test.jsonl`) | same clone (`instructions_registry`) |
| LiveCodeBench v6 | `livecodebench/code_generation_lite` on **HuggingFace** | the **`LiveCodeBench` clone** (`lcb_runner`) |

Note the asymmetry between the last two. IFBench needs **only** the clone — its
problems ship inside the repo. LiveCodeBench needs **both**: the clone supplies
the grader, the Hub supplies the problems.

`setup_benchmarks.sh` pins both checkouts to the revisions the published runs
used (IFBench `1091c4c3`, LiveCodeBench `28fef95e`) and fetches the
LiveCodeBench dataset. The pins matter: IFBench's checkers define what counts
as following an instruction and `lcb_runner` defines what counts as a passing
program, so a later revision can shift scores with no change on our side.

Override the checkout locations with `IFBENCH_DIR` / `LCB_DIR` — the builders
and the graders both read them. `build_evals.py --list` prints the math
sources.

## 1. The three arms

| arm | flag |
|---|---|
| `pass@k` | `--mode pass8` |
| `rev@k` | `--mode rev8` |
| FLEx | `--mode flex8` |

`flex8` wires in the contrastive logits processor and the twin scheduler
automatically. A `pass8`/`rev8` baseline that should sit on the same numerical
substrate takes `--force_flex_engine` (appends `_flexeng`). The two engines
differ by several points on `maj@k`, so never mix them inside one `maj@k`
comparison. The published IFBench and LiveCodeBench baselines all set the flag;
the math baselines do not, so match whichever set you compare against.

## 2. Evaluations and verifiers

| eval | `--eval` | N | verifier | feedback |
|---|---|---|---|---|
| AIME 2025 | `aime25` | 30 | `verify_pool.py` (math_verify) | generic |
| AIME 2026 | `aime26` | 30 | `verify_pool.py` | generic |
| HMMT Feb 2026 | `hmmt26` | 33 | `verify_pool.py` | generic |
| IMO-AnswerBench | `imo_answerbench` | 400 | `verify_pool.py` | generic |
| IFBench | `ifbench_test` | 300 | `ifbench_verify.py` + `verify_pool_ifbench.py` | which-failed |
| LiveCodeBench v6 | `livecodebench_v6_1055` | 1055 | `lcb_verify.py` + `verify_pool_lcb.py` | execution |

`--eval` also accepts `imobench2`, the pre-release name for `imo_answerbench`.
It is hidden from `--help` but still loads the same 400 problems, so result
directories written under the old token keep resolving. The token you pass is
the one that appears in the output path, so an old name resumes an old run and
the new name starts a fresh tree.

Feedback is fixed per eval and not user-selectable. Math answers are extracted
from `\boxed{}`, code from the last ```` ```python ```` fence; IFBench checks
constraints against the whole response.

## 3. Hyperparameters differ by domain

| domain | `--flex_direction` | λ | α | seeds | length and rope |
|---|---|---|---|---|---|
| **math** (aime25/26, hmmt26, imo_answerbench) | `forward` | 0.8 | 1e-3 | 42–46 | `--max_tokens 16384 --max_model_len 163840 --rope_scaling_factor 4.0` |
| **IF** (ifbench_test) | `forward` | 0.8 | 1e-5 | 42 | `--max_tokens 4096 --max_model_len 32768` |
| **code** (livecodebench_v6_1055) | **`reverse`** | 0.2 | 1e-6 | 42 | `--max_tokens 8192 --max_model_len 81920 --rope_scaling_factor 2.0` |

`--rope_scaling_factor` is a **Qwen3** setting; the published granite and
Ministral runs pass no YaRN at all. On Qwen3 it is also the default for `rev8`
and `flex8` (4.0 on math, 2.0 elsewhere) and `max_model_len` is raised to
`native × factor` with it, so the two math flags above only matter if you set
one of them by hand — `--rope_scaling_factor 4.0 --max_model_len 81920` is the
one combination to avoid, since the chain then overflows around turn 6.

The direction flip is a result, not a configuration detail — see
[METHOD.md](METHOD.md#direction).

**The comparison bar therefore differs by domain:** math and IF against
`pass@8`, code against `rev@8`. Comparing FLEx to `rev` on math, or to `pass`
on code, measures against a baseline nobody would run.

Qwen3 sampling is fixed at `temp=0.7, top_p=1.0, top_k=-1`.

### Resulting cell names

```
pass8_mt16384_yarn4_flexeng
rev8_mt8192_yarn2_flexeng
flex8_lam0.8_alpha0.001_mt16384_yarn4                       math
flex8_lam0.8_alpha1e-05_yarn2                               IF
flex8_lam0.2_alpha1e-06_mt8192_yarn2_rev                    code
```

## 4. One cell per family

```bash
# Qwen3 — math, FLEx
python scripts/core/run_eval.py \
  --model "$MODELS_DIR/Qwen3-8B" --model_name Qwen3-8B \
  --eval aime25 --temp 0.7 --k 8 --seed 42 --mode flex8 \
  --flex_lambda 0.8 --flex_alpha 0.001 \
  --tp 1 --max_model_len 163840 --max_tokens 16384 --rope_scaling_factor 4.0

# granite-3.3 — IFBench, FLEx
python scripts/core/run_eval.py \
  --model "$MODELS_DIR/granite-3.3-8b-instruct" --model_name granite-3.3-8b-instruct \
  --eval ifbench_test --temp 0.7 --k 8 --seed 42 --mode flex8 \
  --flex_lambda 0.8 --flex_alpha 1e-05 \
  --tp 1 --max_model_len 32768 --max_tokens 4096

# Ministral-3 — LiveCodeBench, FLEx (reverse contrast)
python scripts/core/run_eval.py \
  --model "$MODELS_DIR/Ministral-3-8B-Instruct-2512-BF16" \
  --model_name Ministral-3-8B-Instruct-2512-BF16 \
  --eval livecodebench_v6_1055 --temp 0.7 --k 8 --seed 42 --mode flex8 \
  --flex_lambda 0.2 --flex_alpha 1e-06 --flex_direction reverse \
  --tp 1 --max_model_len 81920 --max_tokens 8192 --rope_scaling_factor 2.0

# the matching baselines
python scripts/core/run_eval.py ... --mode pass8 --force_flex_engine
python scripts/core/run_eval.py ... --mode rev8  --force_flex_engine
```

Each run writes `summary.json` (with `pass_at_k`), `raw.jsonl` (one record per
problem × turn) and `config.json` under
`$RESULTS_ROOT/{model_name}/{eval}/temp{T}/{cell_name}/`.

## 5. Long chains (k > 8)

Past `k = 8` the accumulated history overflows the context window. Both arms
need truncation, and the comparison is only fair if both get it:

```bash
--mode flex8 --flex_history random_k --flex_history_k 7     # FLEx
--mode rev8  --rev_history  random_k --rev_history_k 7      # baseline
```

`--flex_history` is also the K-ablation axis — sweeping K measures how many
prior failures the contrast needs. In the published runs, FLEx needs truncation
from k=16 (it elongates responses, so its context fills sooner), the rev
baseline only from k=64.

## 6. Running at scale

Nothing here is tied to a particular cluster. Generate a command file, then
submit it as a Slurm job array:

```bash
python scripts/launch/make_cells.py \
    --model "$MODELS_DIR/Qwen3-8B" --eval aime25 --arm flex \
    --lam 0.2 0.4 0.6 0.8 --alpha 1e-3 1e-5 --seed 42 43 44 > cells.txt

GPUS=1 TIME=24:00:00 bash scripts/launch/submit.sh cells.txt
```

`make_cells.py` applies the per-domain defaults from the table above, so you
only pass what varies. `--shards N` splits the problem set across N tasks.

`submit.sh` passes only portable sbatch options and emits nothing
site-specific unless you ask for it:

| variable | default |
|---|---|
| `GPUS`, `CPUS`, `MEM`, `TIME` | `1`, `8`, `64G`, `24:00:00` |
| `PARTITION`, `ACCOUNT`, `QOS` | unset — the flag is omitted entirely |
| `MAX_PARALLEL` | unset — no cap on concurrent array tasks |
| `GPU_FLAG` | `--gpus-per-task=$GPUS`; set to `--gres=gpu:N` on older Slurm |

`DRYRUN=1` prints the sbatch line without submitting. Slurm is not required —
the command file is just shell, so `bash cells.txt` or
`parallel -j4 < cells.txt` work too.


## 7. Traps worth knowing

- **Shard paths infix.** `naming.py` writes `_shard<i>of<n>` before trailing
  flags such as `_flexeng`. Appending it to the full cell name produces a
  directory that never matches, silently disabling resume.
- **vLLM is not run-to-run reproducible.** ~42% of turn-0 answers differ
  between same-seed runs, and the rate grows with tensor parallelism. Two
  independent runs are not a paired comparison; use within-run truncation for
  k-trends and add seeds to shrink the noise floor.
- **Winner's curse on small evals.** AIME and HMMT carry 30–33 problems, so one
  problem is ~3 pp. A best-of-N-cells maximum there is not an effect size;
  report a median across cells, or add seeds.
