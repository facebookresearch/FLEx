# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the Apache License, Version 2.0
# found in the LICENSE file in the root directory of this source tree.

"""Thin adapter around LiveCodeBench's check_correctness.

  extract_code(text) -> str          last ```python fence
  verify_code(gold_json, generation, timeout=6) -> (passed, metadata)
      gold_json is our JSONL "gold" field:
      {"inputs": [...], "outputs": [...], "fn_name": str|None}
  format_execution_feedback(metadata) -> str   LCB-style feedback text

Called from a subprocess (verify_lcb_one.py) so LCB's multiprocessing +
SIGALRM never nests inside vLLM's asyncio loop.
"""
from __future__ import annotations
import os as _os
FLEX_ROOT = _os.environ.get("FLEX_ROOT") or _os.path.dirname(_os.path.dirname(
    _os.path.dirname(_os.path.abspath(__file__))))

import json, sys
from pathlib import Path

# Make LCB importable
LCB_ROOT = Path(_os.environ.get("LCB_DIR") or f"{FLEX_ROOT}/LiveCodeBench")
if str(LCB_ROOT) not in sys.path:
    sys.path.insert(0, str(LCB_ROOT))


import re as _re
_PY_FENCE_RE = _re.compile(r"```python\s*\n(.*?)```", _re.DOTALL)
_ANY_FENCE_RE = _re.compile(r"```(\w*)\s*\n(.*?)```", _re.DOTALL)
_HAS_DEF_RE = _re.compile(r"^(class |def )", _re.MULTILINE)


def extract_code(text: str) -> str:
    """Extract the intended final-solution code block from a model response.

    For responses with more than one python block:
      1. prefer the LAST ```python block (mirrors math's last-\boxed{} wins)
      2. unless it is <200 chars or has no top-level class/def, in which case
         fall back to the longest earlier block that does have one -- the common
         "solution + short test-driver" pattern
      3. if there is no ```python block at all, use the last ``` block

    Coupled to a prompt-side instruction telling the model to put its final
    solution in the last ```python block and use plain ``` for snippets.
    """
    if not text:
        return ""
    blocks = _PY_FENCE_RE.findall(text)
    if not blocks:
        # No python-tagged fences — fall back to last generic fence (LCB default).
        m = list(_ANY_FENCE_RE.finditer(text))
        if not m:
            return ""
        return m[-1].group(2).rstrip("\n") + "\n"

    last = blocks[-1]
    if len(last) < 200 or not _HAS_DEF_RE.search(last):
        # Prefer the longest earlier python block with a top-level class/def.
        earlier = [b for b in blocks[:-1] if _HAS_DEF_RE.search(b)]
        if earlier:
            return max(earlier, key=len).rstrip("\n") + "\n"
    return last.rstrip("\n") + "\n"


def verify_code(gold_json: str, generation: str, timeout: int = 6) -> tuple[bool, dict]:
    """Run generation's extracted code against gold's tests.

    generation may be either the raw model output (containing ```python``` fences)
    or already-extracted code — we attempt fence-extraction, and if that yields
    empty, treat generation as raw code.

    Returns (all_passed, metadata_dict). metadata_dict is what LCB's
    check_correctness sets and what get_check_prompt consumes to format the
    execution feedback.
    """
    from lcb_runner.evaluation.compute_code_generation_metrics import check_correctness

    code = extract_code(generation)
    if not code.strip():
        # No fence found: treat `generation` as already-extracted code.
        code = generation
    if not code.strip():
        return False, {"error_code": -1, "error": "empty generation",
                       "inputs": "", "output": "", "expected": ""}
    # LCB's sample dict has one required field: input_output (JSON string).
    sample = {"input_output": gold_json}
    try:
        result_list, metadata_list = check_correctness(sample, code, timeout=timeout, debug=False)
    except IndexError as e:
        # LCB's check_correctness whole-Manager global timeout path fills result
        # but never appends to metadata_list (upstream bug in
        # compute_code_generation_metrics.py:50-53). The IndexError on
        # metadata_list[0] is our only signal that it was a wall-clock TLE at
        # the manager level, NOT a compile failure. Classify as TLE (-3).
        return False, {"error_code": -3, "error": f"check_correctness Manager-timeout (TLE): {e}",
                       "inputs": "", "output": "", "expected": ""}
    except Exception as e:
        return False, {"error_code": -1, "error": f"check_correctness raised: {type(e).__name__}: {e}",
                       "inputs": "", "output": "", "expected": ""}
    if not result_list:
        # No results returned = same Manager-timeout condition, just caught earlier.
        return False, {"error_code": -3, "error": "check_correctness returned no results (Manager global timeout / TLE)",
                       "inputs": "", "output": "", "expected": ""}
    # result_list is [1 or 0 or -1..-4 per test]. All must be 1 (True) for pass.
    all_pass = all(r == True or r == 1 for r in result_list)
    # metadata_list is a list of per-test metadata dicts (or a single dict).
    # For the feedback we want the FIRST failure's metadata.
    md = {}
    if isinstance(metadata_list, list) and metadata_list:
        # metadata_list may be a list-of-lists or list-of-dicts depending on how LCB stored it
        for m in metadata_list:
            if isinstance(m, dict) and m.get("error_code", 0) != 0:
                md = m
                break
        if not md:
            md = metadata_list[0] if isinstance(metadata_list[0], dict) else {}
    elif isinstance(metadata_list, dict):
        md = metadata_list
    # Truncate long IO for the feedback to avoid blowing context
    for key in ("inputs", "output", "expected"):
        if key in md and isinstance(md[key], str) and len(md[key]) > 500:
            md[key] = md[key][:250] + "  ...[truncated]...  " + md[key][-100:]
    return all_pass, md


def format_execution_feedback(metadata: dict) -> str:
    """Turn metadata into 'The above code is incorrect and got X' text.

    LCB's own get_check_prompt has annoying side-imports; we recreate its
    message format directly. Handles the actual metadata shape emitted by
    the current LCB testing_util.
    """
    if not metadata:
        return "The above Python code is incorrect. Please try again."
    err_code = metadata.get("error_code", 0)
    err_msg = metadata.get("error_message") or metadata.get("error", "")
    inputs = metadata.get("inputs", "")
    output = metadata.get("output", "")
    expected = metadata.get("expected", "")

    # Truncate long strings to keep the prompt bounded.
    def trunc(s, n=400):
        s = str(s)
        return s if len(s) <= n else s[:n // 2] + "  ...[truncated]...  " + s[-n // 4:]

    inputs, output, expected, err_msg = trunc(inputs), trunc(output), trunc(expected), trunc(err_msg, 300)

    if err_code == -1:
        return f"The above code is incorrect and got a compilation error.\n{err_msg}"
    if err_code == -2:
        return (f"The above code is incorrect and got a wrong answer.\n"
                f"Input: {inputs}\nGenerated Output: {output}\nExpected: {expected}")
    if err_code == -3:
        return (f"The above code is incorrect and got time limit exceeded.\n"
                f"{err_msg}\nInput: {inputs}\nExpected: {expected}")
    if err_code == -4:
        return (f"The above code is incorrect and got a runtime error.\n"
                f"Input: {inputs}\nExpected: {expected}\n{err_msg}")
    # Fallback for any other shape
    parts = ["The above code is incorrect."]
    if err_msg: parts.append(f"Reason: {err_msg}")
    if inputs:  parts.append(f"Input: {inputs}")
    if output:  parts.append(f"Got: {output}")
    if expected: parts.append(f"Expected: {expected}")
    return "\n".join(parts)


def format_generic_feedback() -> str:
    """Content-free feedback. Fallback when no execution metadata is available."""
    return ("The above Python code is incorrect: it did not pass the provided test cases. "
            "Please try again, reasoning step by step, and place your complete Python solution "
            "inside a single ```python ... ``` code block.")
