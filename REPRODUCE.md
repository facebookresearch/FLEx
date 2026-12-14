# Running the evaluations

Three arms — `pass@k`, `rev@k`, FLEx — across three model families and six
evaluations, all through `scripts/core/run_eval.py`.

See [METHOD.md](METHOD.md) for what the method does; this file is the operational
guide.

## 0. Setup

```bash
# from the repo root; activate_env.sh picks up ./venv
python3.11 -m venv venv && source venv/bin/activate
pip install -r requirements.txt       # vLLM and torch are pinned exactly; see the notes there

export FLEX_ROOT=/path/to/this/checkout
export MODELS_DIR=/path/to/weights
# weights for each model you run, e.g.
hf download Qwen/Qwen3-8B --local-dir "$MODELS_DIR/Qwen3-8B"
# scheduler settings are only needed by submit.sh; see section 6
source scripts/launch/activate_env.sh --check   # prints versions, flags a torch/vLLM CUDA mismatch
```

torch comes from PyPI with the rest of `requirements.txt`; its default 2.11.0
wheel is built for CUDA 13, matching vLLM 0.23.0. Do not install the `+cu128`
wheels from the PyTorch index first: they still satisfy the pin, but the CUDA
12/13 mix generates about 3.7× slower. The published runs used `+cu128`; the
CUDA 13 build draws different samples, so compare means over seeds (section 4).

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

IFBench needs only the clone (its problems ship inside the repo); LiveCodeBench
needs both — clone for the grader, Hub for the problems.

`setup_benchmarks.sh` pins both checkouts to the published revisions (IFBench
`1091c4c3`, LiveCodeBench `28fef95e`). The pins define what counts as a passing
program or a followed instruction, so a later revision shifts scores on its own.
Override locations with `IFBENCH_DIR` / `LCB_DIR`.

## 1. The three arms

| arm | flag |
|---|---|
| `pass@k` | `--mode pass8` |
| `rev@k` | `--mode rev8` |
| FLEx | `--mode flex8` |

`flex8` wires in the contrastive logits processor and the paired scheduler
automatically. A `pass8`/`rev8` baseline that should sit on the same numerical
substrate takes `--force_flex_engine` (appends `_flexeng`). The two engines
draw different samples, so never mix them inside one comparison. `make_runs.py`
sets the flag on every baseline it emits, for every domain — engine-match yours
the same way.

## 2. Evaluations and verifiers

| eval | `--eval` | N | verifier | feedback |
|---|---|---|---|---|
| AIME 2025 | `aime25` | 30 | `verify_pool.py` (math_verify) | generic |
| AIME 2026 | `aime26` | 30 | `verify_pool.py` | generic |
| HMMT Feb 2026 | `hmmt26` | 33 | `verify_pool.py` | generic |
| IMO-AnswerBench | `imo_answerbench` | 400 | `verify_pool.py` | generic |
| IFBench | `ifbench_test` | 300 | `ifbench_verify.py` + `verify_pool_ifbench.py` | which-failed |
| LiveCodeBench v6 | `livecodebench_v6_1055` | 1055 | `lcb_verify.py` + `verify_pool_lcb.py` | execution |

`--eval` also accepts `imobench2`, the pre-release alias for `imo_answerbench`
(hidden from `--help`, same 400 problems). The token you pass appears in the
output path, so the old name resumes an old run and the new one starts fresh.

Feedback is fixed per eval. Math answers are extracted from `\boxed{}`, code
from the last ```` ```python ```` fence; IFBench checks the whole response.

## 3. Hyperparameters

Length and rope are per domain:

| domain | seeds | length | rope (Qwen3 only) |
|---|---|---|---|
| **math** (aime25/26, hmmt26, imo_answerbench) | 42–46 | `--max_tokens 16384 --max_model_len 163840` | `4.0` |
| **IF** (ifbench_test) | 42 | `--max_tokens 4096 --max_model_len 32768` | `2.0` |
| **code** (livecodebench_v6_1055) | 42 | `--max_tokens 8192 --max_model_len 81920` | `2.0` |

λ, α and direction are per family **and** domain. The optimum moves across
families, so applying Qwen3's config to another family misreads the method:

| family | math / IMO | IFBench | LiveCodeBench |
|---|---|---|---|
| **Qwen3** | 0.8 / 1e-3 `forward` | 0.8 / 1e-5 `forward` | 0.2 / 1e-6 **`reverse`** |
| **granite-3.3** | 0.2 / 1e-4 `forward` | 0.2 / 1e-4 `forward` | 0.1 / 1e-4 `forward` |
| **Ministral-3** | 0.2 / 1e-8 `forward` | 0.2 / 1e-2 `forward` | 0.2 / 1e-4 `forward` |

Qwen3 on code is the **only** combination that runs `reverse`; everything else is
`forward`. `make_runs.py` resolves all of this from `--eval` and the family.

`--rope_scaling_factor` is **Qwen3-only** — granite and Ministral pass no YaRN.
On Qwen3 it defaults per domain for `rev8`/`flex8` and raises `max_model_len`
to `native × factor`. Only `max_model_len` is inferred: **`--max_tokens` is
never derived — always pass it.** Omitting it on a math run silently generates
at 8192 instead of 16384 and the numbers will not match.
Avoid `--rope_scaling_factor 4.0 --max_model_len 81920`: the chain overflows
around turn 6, roughly 80 minutes in.

The direction flip is a result, not a tuning detail — see
[METHOD.md](METHOD.md#direction). **The comparison bar differs by domain:**
math and IF against `pass@8`, code against `rev@8`.

Qwen3 sampling is fixed at `temp=0.7, top_p=1.0, top_k=-1`. FLEx samples the
combined logits itself, applying `--top_p`, `--top_k` and `--min_p` to the
boosted side before the contrast. `--repetition_penalty` has no such path and
is rejected for `flex8`.

### Resulting run names

```
pass8_mt16384_yarn4_flexeng
rev8_mt8192_yarn2_flexeng
flex8_lam0.8_alpha0.001_mt16384_yarn4                       Qwen3 math
flex8_lam0.8_alpha1e-05_yarn2                               Qwen3 IF
flex8_lam0.2_alpha1e-06_mt8192_yarn2_reverse                Qwen3 code
```

## 4. One run per family

```bash
# Qwen3 — math, FLEx
python scripts/core/run_eval.py \
  --model "$MODELS_DIR/Qwen3-8B" --model_name Qwen3-8B \
  --eval aime25 --temp 0.7 --k 8 --seed 42 --mode flex8 \
  --flex_lambda 0.8 --flex_alpha 0.001 \
  --tp 1 --max_model_len 163840 --max_tokens 16384 --rope_scaling_factor 4.0

# granite-3.3 — IFBench, FLEx (no YaRN off Qwen3)
python scripts/core/run_eval.py \
  --model "$MODELS_DIR/granite-3.3-8b-instruct" --model_name granite-3.3-8b-instruct \
  --eval ifbench_test --temp 0.7 --k 8 --seed 42 --mode flex8 \
  --flex_lambda 0.2 --flex_alpha 1e-04 \
  --tp 1 --max_model_len 32768 --max_tokens 4096

# Qwen3 — LiveCodeBench, FLEx (the one reverse-contrast run)
python scripts/core/run_eval.py \
  --model "$MODELS_DIR/Qwen3-8B" --model_name Qwen3-8B \
  --eval livecodebench_v6_1055 --temp 0.7 --k 8 --seed 42 --mode flex8 \
  --flex_lambda 0.2 --flex_alpha 1e-06 --flex_direction reverse \
  --tp 1 --max_model_len 81920 --max_tokens 8192 --rope_scaling_factor 2.0

# the matching baselines
python scripts/core/run_eval.py ... --mode pass8 --force_flex_engine
python scripts/core/run_eval.py ... --mode rev8  --force_flex_engine
```

Each run writes `summary.json` (with `pass_at_k`), `raw.jsonl` (one record per
problem × turn) and `config.json` under
`$RESULTS_ROOT/{model_name}/{eval}/temp{T}/{run_name}/`.

The math evals are small — 30–33 problems, so one problem is ~3 pp. Average
over 5 or more seeds before reading an effect size.

## 5. Long chains (k > 8)

Past `k = 8` the accumulated history overflows the context window. Both arms
need truncation, and the comparison is only fair if both get it:

```bash
--mode flex8 --flex_history random_k --flex_history_k 7     # FLEx
--mode rev8  --rev_history  random_k --rev_history_k 7      # baseline
```

`--flex_history` doubles as the K-ablation axis. In the published runs FLEx
needs truncation from k=16 (it elongates responses), rev only from k=64.

## 6. Running at scale

Nothing is tied to a particular cluster. Generate a command file, then submit
it as a Slurm job array:

```bash
python scripts/launch/make_runs.py \
    --model "$MODELS_DIR/Qwen3-8B" --eval aime25 --arm flex \
    --lam 0.2 0.4 0.6 0.8 --alpha 1e-3 1e-5 --seed 42 43 44 > runs.txt

GPUS=1 TIME=24:00:00 bash scripts/launch/submit.sh runs.txt
```

`make_runs.py` applies the per-domain defaults, so you pass only what varies;
`--shards N` splits the problem set across N tasks, each writing its own
`..._shard{i}of{N}...` directory. Once every shard has finished, merge them
into the directory an unsharded run would use, with `summary.json` recomputed
over all problems:

```bash
python scripts/launch/merge_shards.py "$RESULTS_ROOT/Qwen3-8B/aime25/temp0.7/<run>_shard0of4<suffix>"
```

Any one shard directory is enough; the script finds its siblings and refuses
to merge if a shard is missing, unfinished, or ran with a different config.

`submit.sh` passes only portable sbatch options:

| variable | default |
|---|---|
| `GPUS`, `CPUS`, `MEM`, `TIME` | `1`, `8`, `64G`, `24:00:00` |
| `PARTITION`, `ACCOUNT`, `QOS` | unset — the flag is omitted entirely |
| `MAX_PARALLEL` | unset — no cap on concurrent array tasks |
| `GPU_FLAG` | `--gpus-per-task=$GPUS`; set to `--gres=gpu:N` on older Slurm |

`DRYRUN=1` prints the sbatch line without submitting. Slurm is not required —
the command file is just shell, so `bash runs.txt` or
`parallel -j4 < runs.txt` work too.
