# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the Apache License, Version 2.0
# found in the LICENSE file in the root directory of this source tree.

"""Hard process-level timeout wrapper for math-verify.

Why: math-verify uses latex2sympy2 + sympy, which can spin in C code on
adversarial latex. signal.alarm() doesn't reliably interrupt those calls,
so we fork a worker process and kill it if it overruns.

Usage:
    from safe_verify import safe_verify
    is_correct = safe_verify(gold_str, pred_str, timeout=5.0)
"""
import multiprocessing as mp
from typing import Optional


def _worker(gold: str, pred: str, q: mp.Queue, wrap_pred: bool = False) -> None:
    try:
        from math_verify import parse, verify, ExprExtractionConfig, LatexExtractionConfig
        cfg = [LatexExtractionConfig(), ExprExtractionConfig()]
        gold_p = parse(f"${gold}$" if not gold.strip().startswith("$") else gold, extraction_config=cfg)
        # Same gold/pred $-wrapping asymmetry as verify_pool.py -- see the long
        # comment there. wrap_pred=False is the historical (buggy) behaviour and
        # stays the default so existing scores are reproducible.
        p = pred
        if wrap_pred and p and not p.strip().startswith("$"):
            p = f"${p}$"
        pred_p = parse(p, extraction_config=cfg)
        q.put(("ok", bool(verify(gold_p, pred_p))))
    except Exception as e:
        q.put(("err", f"{type(e).__name__}: {e}"))


# Use spawn to avoid CUDA/fork issues when called from vllm process.
_CTX = mp.get_context("spawn")


def safe_verify(gold: str, pred: str, timeout: float = 5.0,
                wrap_pred: bool = False) -> Optional[bool]:
    """Returns True/False if verify succeeded, None on timeout or error.

    Treat None as 'not correct' for pass@k metrics.
    """
    q: mp.Queue = _CTX.Queue()
    p = _CTX.Process(target=_worker, args=(gold, pred, q, wrap_pred), daemon=True)
    p.start()
    p.join(timeout)
    if p.is_alive():
        p.terminate()
        p.join(1.0)
        if p.is_alive():
            p.kill()
        return None
    try:
        status, payload = q.get_nowait()
    except Exception:
        return None
    if status == "ok":
        return payload
    return None


if __name__ == "__main__":
    import time
    cases = [
        ("42", "$\\boxed{42}$", True),
        ("1/2", "$\\boxed{1/2}$", True),
        ("0", "$\\boxed{\\int_0^\\infty \\frac{x^2 \\sin(x) e^{-x}}{(1+x^2)^3} dx}$", False),
        ("1", "no box here", False),
    ]
    for gold, pred, expected in cases:
        t = time.time()
        r = safe_verify(gold, pred, timeout=5.0)
        ok = "OK" if (r is True) == expected else "FAIL"
        print(f"  {ok} [{time.time()-t:.2f}s] expected={expected} got={r}  pred={pred[:60]!r}")
