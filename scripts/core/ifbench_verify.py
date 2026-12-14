# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the Apache License, Version 2.0
# found in the LICENSE file in the root directory of this source tree.

"""IFBench verifier: wraps allenai/IFBench evaluation_lib for run_eval.py.

Interface mirrors lcb_verify.py:
- verify_ifbench(gold_json, response) -> (all_followed, metadata)
- format_which_failed_feedback(metadata) -> str
- format_ifbench_generic_feedback() -> str
"""
from __future__ import annotations
import os as _os
FLEX_ROOT = _os.environ.get("FLEX_ROOT") or _os.path.dirname(_os.path.dirname(
    _os.path.dirname(_os.path.abspath(__file__))))

import json, sys, os

_IFBENCH_DIR = _os.environ.get("IFBENCH_DIR") or f"{FLEX_ROOT}/IFBench"
if _IFBENCH_DIR not in sys.path:
    sys.path.insert(0, _IFBENCH_DIR)

# Silence absl chatter emitted by upstream evaluation_lib
os.environ.setdefault("ABSL_LOGGING_MIN_LOG_LEVEL", "3")

_instructions_registry = None

def _lazy_import():
    global _instructions_registry
    if _instructions_registry is None:
        import instructions_registry
        _instructions_registry = instructions_registry
    return _instructions_registry


def verify_ifbench(gold_json: str, response: str) -> tuple[bool, dict]:
    """Run IFBench's 'loose' verification (paper default) on a single (gold, response) pair.

    gold_json: JSON string with keys:
      - instruction_id_list: list[str]
      - kwargs:              list[dict]   (per-constraint kwargs, may contain nulls)
      - prompt:              str          (original prompt, required by some checkers)
    Returns: (all_followed, metadata) where metadata = {
        "follow_instruction_list": list[bool],
        "failed_instruction_ids":  list[str],
        "instruction_id_list":     list[str],
    }
    """
    try:
        gold = json.loads(gold_json)
    except Exception as e:
        return False, {"error": f"gold_json parse: {e}",
                       "follow_instruction_list": [], "failed_instruction_ids": [],
                       "instruction_id_list": []}

    inst_ids = gold.get("instruction_id_list", [])
    kwargs_list = gold.get("kwargs", [])
    prompt = gold.get("prompt", "")

    reg = _lazy_import()

    if not response or not response.strip():
        return False, {"follow_instruction_list": [False] * len(inst_ids),
                       "failed_instruction_ids": list(inst_ids),
                       "instruction_id_list": list(inst_ids)}

    # Loose grading: try several minor edits (strip first/last line, remove markdown italics)
    r = response.split("\n")
    variants = [
        response,
        response.replace("*", ""),
        "\n".join(r[1:]).strip(),
        "\n".join(r[:-1]).strip(),
        "\n".join(r[1:-1]).strip(),
        "\n".join(r[1:]).strip().replace("*", ""),
        "\n".join(r[:-1]).strip().replace("*", ""),
        "\n".join(r[1:-1]).strip().replace("*", ""),
    ]

    follow = []
    for idx, iid in enumerate(inst_ids):
        try:
            cls = reg.INSTRUCTION_DICT[iid]
            inst = cls(iid)
            kw = {k: v for k, v in (kwargs_list[idx] or {}).items() if v is not None}
            inst.build_description(**kw)
            args = inst.get_instruction_args()
            if args and "prompt" in args:
                inst.build_description(prompt=prompt)
            ok = False
            for v in variants:
                if v.strip() and inst.check_following(v):
                    ok = True
                    break
            follow.append(bool(ok))
        except Exception:
            follow.append(False)

    failed = [iid for iid, ok in zip(inst_ids, follow) if not ok]
    return all(follow) if follow else False, {
        "follow_instruction_list": follow,
        "failed_instruction_ids": failed,
        "instruction_id_list": list(inst_ids),
    }


def format_which_failed_feedback(metadata: dict) -> str:
    """List the constraint ids that failed on the last attempt."""
    failed = metadata.get("failed_instruction_ids") if metadata else None
    if not failed:
        return format_ifbench_generic_feedback()
    ids = ", ".join(f"`{i}`" for i in failed)
    return (f"Your response did not follow the following constraint(s): {ids}. "
            f"Please revise the response to satisfy all constraints and try again.")


def format_ifbench_generic_feedback() -> str:
    return ("Your response did not follow all instructions. "
            "Please revise the response to satisfy all constraints and try again.")


if __name__ == "__main__":
    gold = json.dumps({
        "instruction_id_list": ["count:keywords_multiple"],
        "kwargs": [{"keyword1": "apple", "keyword2": "banana", "keyword3": "cherry",
                    "keyword4": "date", "keyword5": "elderberry"}],
        "prompt": "test prompt",
    })
    ok, md = verify_ifbench(gold, "apple banana cherry date elderberry")
    print("case A (single mention each):", ok, md)
    # count:keywords_multiple expects keyword1 once, keyword2 twice, etc.
    resp = "apple banana banana cherry cherry cherry date date date date date " * 2
    ok, md = verify_ifbench(gold, resp)
    print("case B (multiple):", ok, md)
