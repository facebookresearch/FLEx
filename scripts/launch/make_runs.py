# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the Apache License, Version 2.0
# found in the LICENSE file in the root directory of this source tree.

"""Emit one run_eval.py command per line, for scripts/launch/submit.sh.

    python scripts/launch/make_runs.py --model <path> --eval aime25 \
        --arm flex --lam 0.2 0.4 --alpha 1e-3 1e-5 > runs.txt
    bash scripts/launch/submit.sh runs.txt

Defaults (lambda, alpha, direction, length, rope scaling) follow REPRODUCE.md
and are resolved from --eval AND the model family, because the optimum moves
across families. Override any of them explicitly.
"""
from __future__ import annotations

import argparse
import json
import os
import shlex
import sys
from pathlib import Path

FLEX_ROOT = Path(os.environ.get("FLEX_ROOT") or Path(__file__).resolve().parents[2])

# eval -> domain
DOMAIN = {
    "aime25": "math", "aime26": "math", "hmmt26": "math",
    "imo_answerbench": "math",
    "imobench2": "math",                  # deprecated alias
    "ifbench_test": "if",
    "livecodebench_v6_1055": "code",
}

# domain -> (max_tokens, max_model_len)
LENGTH = {"math": (16384, 163840), "if": (4096, 32768), "code": (8192, 81920)}

# YaRN is a Qwen3 setting; granite and Ministral published with none.
QWEN3_YARN = {"math": 4.0, "if": 2.0, "code": 2.0}

# (family, domain) -> (lambda, alpha, direction). The optimum MOVES ACROSS
# FAMILIES, so applying Qwen3's config to another family misreads the method.
# Qwen3 on code is the only combination where reverse wins; all others forward.
FLEX_HP = {
    ("qwen3",     "math"): (0.8, 1e-3, "forward"),
    ("qwen3",     "if"):   (0.8, 1e-5, "forward"),
    ("qwen3",     "code"): (0.2, 1e-6, "reverse"),
    ("granite",   "math"): (0.2, 1e-4, "forward"),
    ("granite",   "if"):   (0.2, 1e-4, "forward"),
    ("granite",   "code"): (0.1, 1e-4, "forward"),
    ("ministral", "math"): (0.2, 1e-8, "forward"),
    ("ministral", "if"):   (0.2, 1e-2, "forward"),
    ("ministral", "code"): (0.2, 1e-4, "forward"),
}


def detect_family(model: str) -> str:
    """Map a model path to one of the three published families."""
    try:
        mtype = json.load(open(Path(model) / "config.json")).get("model_type", "")
    except Exception:
        mtype = ""
    probe = f"{mtype} {Path(model).name}".lower()
    for fam in ("qwen3", "granite", "ministral"):
        if fam in probe:
            return fam
    if "mistral" in probe:
        return "ministral"
    raise SystemExit(
        f"cannot infer family from {model!r}; pass --family explicitly "
        f"(one of qwen3, granite, ministral)")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="path to the HF model directory")
    ap.add_argument("--model-name", help="short name for the output dir (default: basename)")
    ap.add_argument("--eval", required=True, choices=sorted(DOMAIN))
    ap.add_argument("--arm", required=True, choices=["pass", "rev", "flex"])
    ap.add_argument("--family", choices=["qwen3", "granite", "ministral"],
                    help="override family detection (sets lambda/alpha/direction)")
    ap.add_argument("--lam", type=float, nargs="*", help="flex only; default is per family+domain")
    ap.add_argument("--alpha", type=float, nargs="*", help="flex only; default is per family+domain")
    ap.add_argument("--seed", type=int, nargs="*", default=[42])
    ap.add_argument("--shards", type=int, default=1,
                    help="split problems across N tasks; combine with merge_shards.py")
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--tp", type=int, default=1)
    ap.add_argument("--temp", type=float, default=0.7)
    ap.add_argument("--max-tokens", type=int)
    ap.add_argument("--rope-scaling-factor", type=float)
    ap.add_argument("--direction", choices=["forward", "reverse"])
    ap.add_argument("--max-model-len", type=int)
    ap.add_argument("--out-root", default=os.environ.get("RESULTS_ROOT", str(FLEX_ROOT / "results")))
    args = ap.parse_args()

    domain = DOMAIN[args.eval]
    family = args.family or detect_family(args.model)
    def_lam, def_alpha, def_direction = FLEX_HP[(family, domain)]
    def_mt, def_mml = LENGTH[domain]

    mt = args.max_tokens or def_mt
    mml = args.max_model_len or def_mml
    direction = args.direction or def_direction
    yarn = args.rope_scaling_factor
    if yarn is None and family == "qwen3":
        yarn = QWEN3_YARN[domain]
    name = args.model_name or Path(args.model).name
    mode = {"pass": "pass8", "rev": "rev8", "flex": "flex8"}[args.arm]

    lams = (args.lam or [def_lam]) if args.arm == "flex" else [None]
    alphas = (args.alpha or [def_alpha]) if args.arm == "flex" else [None]

    n = 0
    for seed in args.seed:
        for lam in lams:
            for alpha in alphas:
                for shard in range(args.shards):
                    cmd = [
                        sys.executable, str(FLEX_ROOT / "scripts/core/run_eval.py"),
                        "--model", args.model, "--model_name", name,
                        "--eval", args.eval, "--temp", str(args.temp),
                        "--k", str(args.k), "--seed", str(seed),
                        "--mode", mode,
                        "--tp", str(args.tp),
                        "--max_model_len", str(mml),
                        "--max_tokens", str(mt),
                        "--out_root", args.out_root,
                    ]
                    if yarn is not None:
                        cmd += ["--rope_scaling_factor", str(yarn)]
                    if args.arm == "flex":
                        cmd += ["--flex_lambda", f"{lam:g}", "--flex_alpha", f"{alpha:g}",
                                "--flex_direction", direction]
                    else:
                        # Baselines must share the FLEx engine to be comparable.
                        cmd += ["--force_flex_engine"]
                    if args.shards > 1:
                        cmd += ["--problem_shard", f"{shard}/{args.shards}"]
                    print(" ".join(shlex.quote(c) for c in cmd))
                    n += 1
    print(f"# {n} commands  [family={family} domain={domain} "
          f"lam={lams} alpha={alphas} direction={direction}]", file=sys.stderr)


if __name__ == "__main__":
    main()
