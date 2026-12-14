#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the Apache License, Version 2.0
# found in the LICENSE file in the root directory of this source tree.

"""One-shot: convert IFBench_test.jsonl into the repo schema (idx/question/gold).
Gold field packs (instruction_id_list, kwargs, prompt) as a JSON string so the
existing gold-passing plumbing works verbatim.
"""
import os as _os
FLEX_ROOT = _os.environ.get("FLEX_ROOT") or _os.path.dirname(_os.path.dirname(
    _os.path.dirname(_os.path.abspath(__file__))))

import json, sys
from pathlib import Path

IFBENCH_DIR = _os.environ.get("IFBENCH_DIR") or f"{FLEX_ROOT}/IFBench"
SRC = Path(IFBENCH_DIR) / "data" / "IFBench_test.jsonl"
DATA_DIR = Path(_os.environ.get("DATA_DIR") or f"{FLEX_ROOT}/data")
DST = DATA_DIR / "ifbench_test.jsonl"

def main():
    n = 0
    with open(SRC) as fi, open(DST, "w") as fo:
        for line in fi:
            row = json.loads(line)
            gold = json.dumps({
                "instruction_id_list": row["instruction_id_list"],
                "kwargs": row["kwargs"],
                "prompt": row["prompt"],
            })
            out = {"idx": int(row["key"]), "question": row["prompt"], "gold": gold}
            fo.write(json.dumps(out) + "\n")
            n += 1
    print(f"wrote {n} rows to {DST}")

if __name__ == "__main__":
    main()
