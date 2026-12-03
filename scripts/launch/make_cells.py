# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the Apache License, Version 2.0
# found in the LICENSE file in the root directory of this source tree.

"""Emit one run_eval.py command per line, for scripts/launch/submit.sh.

    python scripts/launch/make_cells.py --model <path> --eval aime25 \
        --arm flex --lam 0.2 0.4 --alpha 1e-3 1e-5 > cells.txt
    bash scripts/launch/submit.sh cells.txt

Per-domain defaults (max_tokens, rope scaling, direction) follow REPRODUCE.md
and are applied automatically from --eval; override any of them explicitly.
"""
from __future__ import annotations

import argparse
import os
import shlex
import sys
from pathlib import Path

FLEX_ROOT = Path(os.environ.get("FLEX_ROOT") or Path(__file__).resolve().parents[2])

# eval -> (max_tokens, rope_scaling_factor, flex_direction)
DOMAIN = {
    "aime25":    (16384, 4.0, "forward"),
    "aime26":    (16384, 4.0, "forward"),
    "hmmt26":    (16384, 4.0, "forward"),
    "imo_answerbench": (16384, 4.0, "forward"),
    "imobench2": (16384, 4.0, "forward"),  # deprecated alias
    "ifbench_test": (8192, 2.0, "forward"),
    "livecodebench_v6_1055": (8192, 2.0, "reverse"),
}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="path to the HF model directory")
    ap.add_argument("--model-name", help="short name for the output dir (default: basename)")
    ap.add_argument("--eval", required=True, choices=sorted(DOMAIN))
    ap.add_argument("--arm", required=True, choices=["pass", "rev", "flex"])
    ap.add_argument("--lam", type=float, nargs="*", default=[0.8], help="flex only")
    ap.add_argument("--alpha", type=float, nargs="*", default=[1e-3], help="flex only")
    ap.add_argument("--seed", type=int, nargs="*", default=[42])
    ap.add_argument("--shards", type=int, default=1, help="split problems across N tasks")
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--tp", type=int, default=1)
    ap.add_argument("--temp", type=float, default=0.7)
    ap.add_argument("--max-tokens", type=int)
    ap.add_argument("--rope-scaling-factor", type=float)
    ap.add_argument("--direction", choices=["forward", "reverse"])
    ap.add_argument("--max-model-len", type=int, default=81920)
    ap.add_argument("--out-root", default=os.environ.get("RESULTS_ROOT", str(FLEX_ROOT / "results")))
    args = ap.parse_args()

    mt, yarn, direction = DOMAIN[args.eval]
    mt = args.max_tokens or mt
    yarn = args.rope_scaling_factor or yarn
    direction = args.direction or direction
    name = args.model_name or Path(args.model).name
    mode = {"pass": "pass8", "rev": "rev8", "flex": "flex8"}[args.arm]

    lams = args.lam if args.arm == "flex" else [None]
    alphas = args.alpha if args.arm == "flex" else [None]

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
                        "--max_model_len", str(args.max_model_len),
                        "--max_tokens", str(mt),
                        "--rope_scaling_factor", str(yarn),
                        "--out_root", args.out_root,
                    ]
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
    print(f"# {n} commands", file=sys.stderr)


if __name__ == "__main__":
    main()
