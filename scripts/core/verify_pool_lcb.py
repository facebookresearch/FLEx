# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the Apache License, Version 2.0
# found in the LICENSE file in the root directory of this source tree.

"""Code-verifier pool that dispatches to verify_lcb_one.py subprocesses.

Mirrors VerifyPool's verify_many API so run_eval.py can swap between them.
Uses ThreadPoolExecutor to run subprocess calls in parallel — each subprocess
independently spawns its own multiprocessing.Process + signal.SIGALRM, so
there's no nesting inside vLLM's asyncio loop.

Also exports per-pair metadata (needed for execution feedback) via
a separate `verify_many_with_meta` method.
"""
from __future__ import annotations
import os, sys, json, subprocess, signal
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from typing import Optional

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_VERIFY_SCRIPT = os.path.join(_THIS_DIR, "verify_lcb_one.py")


def _verify_one(gold: str, gen: str, timeout: int, subproc_timeout: float) -> tuple[bool, dict]:
    """Run one verification via subprocess. Returns (passed, metadata).

    Layered defense:
      - Child (verify_lcb_one.py): PR_SET_PDEATHSIG(SIGKILL) + RLIMIT_AS=8G + RLIMIT_CPU=60s
      - Parent (this): subprocess.run wall timeout + start_new_session=True so
        we can killpg() the whole child+grandchildren group on TLE.
    """
    payload = json.dumps({"gold": gold, "gen": gen})
    proc = None
    try:
        # Total wall time = per-test timeout * num_tests + spawn overhead.
        # start_new_session=True makes the child (and its multiprocessing children)
        # a new process group we can kill wholesale on timeout.
        proc = subprocess.Popen(
            [sys.executable, _VERIFY_SCRIPT, "--timeout", str(timeout)],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            text=True, start_new_session=True,
        )
        try:
            stdout, stderr = proc.communicate(input=payload, timeout=subproc_timeout)
        except subprocess.TimeoutExpired:
            # Kill entire process group so grandchildren (LCB's multiprocessing.Process
            # and the generated code it runs) don't survive the parent's death.
            try:
                os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
            except (ProcessLookupError, PermissionError):
                pass
            try:
                proc.communicate(timeout=5)
            except Exception:
                pass
            return False, {"error_code": -3, "error": "verifier subprocess wall-time exceeded (TLE)",
                           "inputs": "", "output": "", "expected": ""}
        rc = proc.returncode
    except Exception as e:
        return False, {"error_code": -1, "error": f"subprocess launch failed: {type(e).__name__}: {e}",
                       "inputs": "", "output": "", "expected": ""}
    p = type("P", (), {"returncode": rc, "stdout": stdout, "stderr": stderr})()
    if p.returncode != 0:
        # Non-zero return code from the verifier subprocess.
        # If it looks like a SIGKILL (137) or SIGXCPU (152) or SIGSEGV (139),
        # the child was killed by kernel/self-defense — treat as TLE/runtime,
        # not compile. Everything else is a genuine wrapper bug -> compile bucket.
        killed_by_signal = p.returncode in (137, 139, 152) or p.returncode < 0
        code = -3 if killed_by_signal else -1
        return False, {"error_code": code,
                       "error": f"subprocess returned {p.returncode}: {p.stderr[:400]}",
                       "inputs": "", "output": "", "expected": ""}
    try:
        out = json.loads(p.stdout)
    except json.JSONDecodeError as e:
        # Empty/malformed stdout usually means the subprocess died before
        # printing (SIGKILL from timeout race, OOM, etc.) — TLE, not compile.
        return False, {"error_code": -3, "error": f"bad subprocess output (likely killed): {e} :: {p.stdout[:300]}",
                       "inputs": "", "output": "", "expected": ""}
    return bool(out.get("passed", False)), out.get("metadata", {})


@dataclass
class CodeVerifyPool:
    n_workers: int = 4
    per_test_timeout: int = 6         # passed to LCB's check_correctness
    subproc_wall_timeout: float = 180  # total wall time per verification call

    # Store last metadata per call so revision loop can read it for feedback messages.
    _last_metadata: dict = None

    def __post_init__(self):
        self._pool = ThreadPoolExecutor(max_workers=self.n_workers)

    def verify_many(self, pairs: list[tuple[str, str]]) -> list[Optional[bool]]:
        """Same shape as VerifyPool.verify_many but expects (gold_json, generation) pairs.
        Stores the per-pair metadata in self.last_metadata (list of dicts)."""
        if not pairs:
            self.last_metadata = []
            return []
        futures = [
            self._pool.submit(_verify_one, gold, gen, self.per_test_timeout, self.subproc_wall_timeout)
            for gold, gen in pairs
        ]
        results = [None] * len(pairs)
        metadata = [{} for _ in pairs]
        for i, fut in enumerate(futures):
            try:
                passed, md = fut.result(timeout=self.subproc_wall_timeout + 10)
                results[i] = passed
                metadata[i] = md
            except Exception as e:
                results[i] = None
                metadata[i] = {"error_code": -1, "error": f"future failed: {type(e).__name__}: {e}"}
        self.last_metadata = metadata
        return results

    def close(self):
        self._pool.shutdown(wait=False, cancel_futures=True)


if __name__ == "__main__":
    # Self-test: verify a trivial passing solution + a failing one.
    gold_pass = json.dumps({"inputs": ["3\n"], "outputs": ["6\n"], "fn_name": None})
    gen_pass = "```python\nn = int(input())\nprint(n * 2)\n```"
    gen_fail = "```python\nn = int(input())\nprint(n + 1)\n```"

    pool = CodeVerifyPool(n_workers=2)
    results = pool.verify_many([(gold_pass, gen_pass), (gold_pass, gen_fail)])
    print("results:", results)
    print("metadata:", pool.last_metadata)
    pool.close()
