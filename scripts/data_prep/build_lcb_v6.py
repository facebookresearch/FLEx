# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the Apache License, Version 2.0
# found in the LICENSE file in the root directory of this source tree.

"""Build the FULL LiveCodeBench v6 dataset (all 1055 problems).

Concatenates test.jsonl..test6.jsonl from the local HF cache (already
present after `hf_hub_download` for v6), applies the same prompt-rendering
logic, and writes data/livecodebench_v6_1055.jsonl.

Row keys match the schema run_eval.py expects, so it consumes the output as-is.
"""
import os as _os
FLEX_ROOT = _os.environ.get("FLEX_ROOT") or _os.path.dirname(_os.path.dirname(
    _os.path.dirname(_os.path.abspath(__file__))))

import base64, glob, json, os, pickle, zlib
from pathlib import Path

# Shards come from the HuggingFace cache for livecodebench/code_generation_lite.
# Resolve the snapshot at run time rather than pinning a revision hash: the
# cache layout is  <HF_HOME>/hub/<repo>/snapshots/<rev>/.  Override with
# LCB_CACHE_DIR to point straight at a snapshot directory.
_HF_HOME = os.environ.get("HF_HOME", os.path.expanduser("~/.cache/huggingface"))
_SNAPSHOTS = os.path.join(
    _HF_HOME, "hub", "datasets--livecodebench--code_generation_lite", "snapshots", "*")


def _resolve_cache_base() -> str:
    override = os.environ.get("LCB_CACHE_DIR")
    if override:
        return override
    found = sorted(glob.glob(_SNAPSHOTS), key=os.path.getmtime, reverse=True)
    if not found:
        raise FileNotFoundError(
            "No local snapshot of livecodebench/code_generation_lite. Fetch it first:\n"
            "  python -c \"from huggingface_hub import snapshot_download; "
            "snapshot_download('livecodebench/code_generation_lite', repo_type='dataset')\"\n"
            f"Searched: {_SNAPSHOTS}  (set LCB_CACHE_DIR to override)"
        )
    return found[0]


CACHE_BASE = _resolve_cache_base()
SHARDS = ["test.jsonl", "test2.jsonl", "test3.jsonl", "test4.jsonl", "test5.jsonl", "test6.jsonl"]
DATA_DIR = Path(os.environ.get("DATA_DIR") or f"{FLEX_ROOT}/data")
OUT_PATH = DATA_DIR / "livecodebench_v6_1055.jsonl"

FORMATTING_WITH_STARTER_CODE = (
    "You will use the following starter code to write the solution to the problem "
    "and enclose your code within delimiters."
)
FORMATTING_WITHOUT_STARTER_CODE = (
    "Read the inputs from stdin solve the problem and write the answer to stdout "
    "(do not directly test on the sample inputs). Enclose your code within "
    "delimiters as follows. Ensure that when the python program runs, it reads "
    "the inputs, runs the algorithm and writes output to STDOUT."
)


def render_prompt(question_content, starter_code):
    prompt = f"### Question:\n{question_content}\n\n"
    if starter_code:
        prompt += f"### Format: {FORMATTING_WITH_STARTER_CODE}\n"
        prompt += f"```python\n{starter_code}\n```\n\n"
    else:
        prompt += f"### Format: {FORMATTING_WITHOUT_STARTER_CODE}\n"
        prompt += "```python\n# YOUR CODE HERE\n```\n\n"
    prompt += "### Answer: (use the provided format with backticks)\n\n"
    return prompt


def parse_private_tests(raw):
    if not raw:
        return []
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        pass
    try:
        return json.loads(pickle.loads(zlib.decompress(base64.b64decode(raw.encode()))))
    except Exception:
        return []


def main():
    problems = []
    for shard in SHARDS:
        p = Path(CACHE_BASE) / shard
        n = 0
        with p.open() as f:
            for line in f:
                if line.strip():
                    problems.append(json.loads(line))
                    n += 1
        print(f"  {shard}: {n}")
    print(f"total: {len(problems)}")

    # Deterministic order: sort by question_id so shard #0 == same problems every time
    problems.sort(key=lambda p: p["question_id"])
    print(f"sorted by question_id (deterministic)")

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with OUT_PATH.open("w") as f:
        for i, p in enumerate(problems):
            pub = json.loads(p["public_test_cases"]) if isinstance(p["public_test_cases"], str) else p["public_test_cases"]
            priv = parse_private_tests(p["private_test_cases"])
            all_tests = list(pub) + list(priv)
            md = p.get("metadata")
            if isinstance(md, str):
                try:
                    md = json.loads(md)
                except Exception:
                    md = {}
            md = md or {}
            fn_name = md.get("func_name")
            gold_blob = {
                "inputs": [t["input"] for t in all_tests],
                "outputs": [t["output"] for t in all_tests],
                "fn_name": fn_name,
            }
            question_str = render_prompt(p["question_content"], p.get("starter_code") or "")
            row = {
                "idx": i,
                "question": question_str,
                "gold": json.dumps(gold_blob),
                "starter_code": p.get("starter_code") or "",
                "difficulty": str(p.get("difficulty", "")).lower(),
                "platform": str(p.get("platform", "")).lower(),
                "question_id": p["question_id"],
                "n_public_tests": len(pub),
                "n_private_tests": len(priv),
            }
            f.write(json.dumps(row) + "\n")
    print(f"wrote {OUT_PATH}")

    import collections
    with OUT_PATH.open() as f:
        rows = [json.loads(l) for l in f]
    c = collections.Counter(r["difficulty"] for r in rows)
    print(f"final difficulty distribution: {dict(c)}")
    print(f"final total: {len(rows)}")


if __name__ == "__main__":
    main()
