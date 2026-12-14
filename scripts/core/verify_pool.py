# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the Apache License, Version 2.0
# found in the LICENSE file in the root directory of this source tree.

"""Pool of long-lived math-verify workers.

Spawns N daemon processes once. Each pulls (gold, pred, request_id) from an
input queue and pushes (request_id, result) to an output queue. Main process
batches its grading calls. If a worker hangs >timeout, we kill it and replace.

This amortizes the ~0.5s spawn cost of safe_verify across calls.
"""
from __future__ import annotations
import os
import time
import multiprocessing as mp
from dataclasses import dataclass
from typing import Optional


_SENTINEL = "__STOP__"

# --- gold/pred $-wrapping asymmetry ---------------------------------------
#
# math_verify only extracts LaTeX it finds inside delimiters ($...$, \[...\],
# \boxed{}). Gold is wrapped when undelimited but pred historically was not,
# so a bare-LaTeX prediction extracted nothing and auto-failed. wrap_pred
# fixes it, opt-in: it changes scores.
WRAP_PRED_DEFAULT = False


def _worker_loop(in_q: mp.Queue, out_q: mp.Queue, wrap_pred: bool = WRAP_PRED_DEFAULT):
    from math_verify import parse, verify, ExprExtractionConfig, LatexExtractionConfig
    cfg = [LatexExtractionConfig(), ExprExtractionConfig()]
    while True:
        try:
            item = in_q.get()
        except (EOFError, KeyboardInterrupt):
            break
        if item == _SENTINEL:
            break
        req_id, gold, pred = item
        try:
            g = gold if gold.lstrip().startswith("$") else f"${gold}$"
            p = pred
            if wrap_pred and p and not p.lstrip().startswith("$"):
                p = f"${p}$"
            gold_p = parse(g, extraction_config=cfg)
            pred_p = parse(p, extraction_config=cfg)
            r = bool(verify(gold_p, pred_p))
            out_q.put((req_id, "ok", r))
        except Exception as e:
            out_q.put((req_id, "err", f"{type(e).__name__}: {e}"))


@dataclass
class VerifyPool:
    n_workers: int = 4
    per_call_timeout: float = 8.0
    wrap_pred: bool = WRAP_PRED_DEFAULT

    def __post_init__(self):
        self._ctx = mp.get_context("spawn")
        self._in_q: mp.Queue = self._ctx.Queue()
        self._out_q: mp.Queue = self._ctx.Queue()
        self._workers: list[mp.Process] = []
        self._next_id = 0
        for _ in range(self.n_workers):
            self._spawn()

    def _spawn(self):
        p = self._ctx.Process(target=_worker_loop,
                              args=(self._in_q, self._out_q, self.wrap_pred), daemon=True)
        p.start()
        self._workers.append(p)

    def _ensure_workers(self):
        alive = [p for p in self._workers if p.is_alive()]
        for _ in range(self.n_workers - len(alive)):
            self._spawn()
        self._workers = [p for p in self._workers if p.is_alive()]

    def verify_many(self, pairs: list[tuple[str, str]]) -> list[Optional[bool]]:
        """Verify a batch of (gold, pred) pairs. None on timeout/error."""
        self._ensure_workers()
        if not pairs:
            return []
        # Submit all
        ids = []
        for gold, pred in pairs:
            rid = self._next_id
            self._next_id += 1
            ids.append(rid)
            self._in_q.put((rid, gold, pred))
        # Collect with per-batch deadline
        results: dict[int, Optional[bool]] = {rid: None for rid in ids}
        deadline = time.time() + self.per_call_timeout * max(1, len(pairs) / self.n_workers)
        remaining = set(ids)
        while remaining and time.time() < deadline:
            try:
                rid, status, payload = self._out_q.get(timeout=min(2.0, max(0.1, deadline - time.time())))
            except Exception:
                continue
            if rid in remaining:
                results[rid] = payload if status == "ok" else None
                remaining.discard(rid)
        # If anything left, workers likely hung — kill & respawn
        if remaining:
            for p in self._workers:
                p.terminate()
            for p in self._workers:
                p.join(1.0)
                if p.is_alive():
                    p.kill()
            self._workers = []
            self._ensure_workers()
        return [results[r] for r in ids]

    def close(self):
        for _ in self._workers:
            try:
                self._in_q.put(_SENTINEL)
            except Exception:
                pass
        for p in self._workers:
            p.join(1.0)
            if p.is_alive():
                p.terminate()
                p.join(0.5)
                if p.is_alive():
                    p.kill()
        self._workers = []


if __name__ == "__main__":
    pool = VerifyPool(n_workers=4, per_call_timeout=8.0)
    cases = [
        ("42", "$\\boxed{42}$", True),
        ("1/2", "$\\boxed{1/2}$", True),
        ("0", "$\\boxed{\\int_0^\\infty \\frac{x^2 \\sin(x) e^{-x}}{(1+x^2)^3} dx}$", False),
        ("1", "no box here", False),
        ("Yes", "$\\boxed{Yes}$", True),
    ] * 6  # 30 calls
    t = time.time()
    rs = pool.verify_many([(g, p) for g, p, _ in cases])
    dt = time.time() - t
    for (g, p, exp), r in zip(cases[:5], rs[:5]):
        ok = "OK" if (r is True) == exp else "FAIL"
        print(f"  {ok} got={r} expected={exp} pred={p[:60]!r}")
    print(f"\n{len(cases)} verifies in {dt:.2f}s ({dt/len(cases)*1000:.0f} ms/call)")
    pool.close()
