# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the Apache License, Version 2.0
# found in the LICENSE file in the root directory of this source tree.

"""Download and normalise the evaluation sets.

No third-party data is vendored here. Each set is fetched from its upstream
source and written to `data/<name>.jsonl` in the one schema the runner reads:

    {"idx": int, "question": str, "gold": str, ...extras}

Written with ensure_ascii=False so rebuilt sets are byte-identical to the
files the published runs used. `question` is the raw problem statement:
run_eval.py appends the per-eval answer-format suffix itself, so it must NOT
be baked in here.

Usage:
    python scripts/data_prep/build_evals.py              # all available
    python scripts/data_prep/build_evals.py aime25 hmmt26
    python scripts/data_prep/build_evals.py --list

LiveCodeBench and IFBench have their own builders; they need an upstream
repo checkout for grading.
"""
from __future__ import annotations

import argparse
import io
import json
import os
import sys
from pathlib import Path

FLEX_ROOT = Path(os.environ.get("FLEX_ROOT") or Path(__file__).resolve().parents[2])
DATA_DIR = Path(os.environ.get("DATA_DIR") or FLEX_ROOT / "data")


# name -> (hf_repo, split, question_field, answer_field)
SOURCES = {
    "aime25": ("math-ai/aime25", "test", "problem", "answer"),
    "aime26": ("math-ai/aime26", "test", "problem", "answer"),
    "hmmt26": ("MathArena/hmmt_feb_2026", "train", "problem", "answer"),
}

# IMO-AnswerBench ships as a CSV in the DeepMind "superhuman" repository rather
# than on the HuggingFace hub. Override with IMOBENCH_SRC to use a local copy.
IMOBENCH_URL = ("https://raw.githubusercontent.com/google-deepmind/superhuman/"
                "main/imobench/answerbench_v2.csv")
IMOBENCH_ENV = "IMOBENCH_SRC"


def _load(repo: str, split: str):
    from datasets import load_dataset
    try:
        return load_dataset(repo, split=split)
    except Exception:
        # Several of these publish under 'train' or 'test' inconsistently.
        other = "train" if split == "test" else "test"
        return load_dataset(repo, split=other)


def build_hf(name: str) -> Path:
    repo, split, qf, af = SOURCES[name]
    print(f"[{name}] loading {repo} ({split})")
    ds = _load(repo, split)
    cols = ds.column_names
    qf = qf if qf in cols else ("question" if "question" in cols else cols[0])
    af = af if af in cols else ("gold" if "gold" in cols else "answer")
    out = DATA_DIR / f"{name}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w") as f:
        for i, ex in enumerate(ds):
            f.write(json.dumps({
                "idx": i,
                "question": ex[qf],
                "gold": str(ex[af]),
            }, ensure_ascii=False) + "\n")
    print(f"[{name}] wrote {len(ds)} -> {out}")
    return out


def build_imobench() -> Path | None:
    import csv
    import urllib.request

    src = os.environ.get(IMOBENCH_ENV)
    if src:
        print(f"[imo_answerbench] reading {src}")
        text = Path(src).read_text()
    else:
        print(f"[imo_answerbench] downloading {IMOBENCH_URL}")
        with urllib.request.urlopen(IMOBENCH_URL) as r:
            text = r.read().decode("utf-8")

    rows = list(csv.DictReader(io.StringIO(text)))
    if not rows:
        raise SystemExit("[imo_answerbench] source parsed to zero rows")

    out = DATA_DIR / "imo_answerbench.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w") as f:
        for i, r in enumerate(rows):
            # Problem text carries leading/trailing whitespace from the CSV, and
            # a few Short Answers end in a sentence period that is not part of
            # the answer — both are normalised away so math_verify sees the bare
            # expression.
            f.write(json.dumps({
                "idx": i,
                "question": r["Problem"].strip(),
                "gold": str(r["Short Answer"]).strip().rstrip("."),
                "problem_id": r["Problem ID"],
                "category": r["Category"],
                "source": r["Source"],
            }, ensure_ascii=False) + "\n")
    print(f"[imo_answerbench] wrote {len(rows)} -> {out}")
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("names", nargs="*", help="subset to build (default: all)")
    ap.add_argument("--list", action="store_true", help="list what can be built")
    args = ap.parse_args()

    buildable = list(SOURCES) + ["imo_answerbench"]
    aliases = {"imobench2": "imo_answerbench"}  # deprecated
    if args.list:
        for n in SOURCES:
            print(f"  {n:15s} {SOURCES[n][0]}")
        print(f"  {'imo_answerbench':15s} {IMOBENCH_URL}")
        print(f"  {'ifbench_test':15s} scripts/data_prep/prep_ifbench.py")
        print(f"  {'livecodebench':15s} scripts/data_prep/build_lcb_v6.py")
        return

    names = [aliases.get(n, n) for n in args.names] or buildable
    unknown = [n for n in names if n not in buildable]
    if unknown:
        raise SystemExit(f"unknown: {unknown}. Try --list.")

    for n in names:
        if n == "imo_answerbench":
            build_imobench()
        else:
            build_hf(n)


if __name__ == "__main__":
    main()
