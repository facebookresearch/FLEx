# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the Apache License, Version 2.0
# found in the LICENSE file in the root directory of this source tree.

"""IFBench verifier pool. Same interface as CodeVerifyPool but in-process (no
subprocess), since IFBench verifiers are pure-Python and safe.
"""
from __future__ import annotations
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Optional

from ifbench_verify import verify_ifbench


@dataclass
class IFVerifyPool:
    n_workers: int = 8
    per_test_timeout: int = 60          # unused; kept for API parity
    subproc_wall_timeout: float = 60.0  # unused; kept for API parity

    _last_metadata: dict = None

    def __post_init__(self):
        self._pool = ThreadPoolExecutor(max_workers=self.n_workers)

    def verify_many(self, pairs: list[tuple[str, str]]) -> list[Optional[bool]]:
        if not pairs:
            self.last_metadata = []
            return []
        futures = [self._pool.submit(verify_ifbench, g, r) for g, r in pairs]
        results = [None] * len(pairs)
        metadata = [{} for _ in pairs]
        for i, fut in enumerate(futures):
            try:
                ok, md = fut.result(timeout=self.subproc_wall_timeout)
                results[i] = bool(ok)
                metadata[i] = md
            except Exception as e:
                results[i] = None
                metadata[i] = {"error": f"{type(e).__name__}: {e}"}
        self.last_metadata = metadata
        return results

    def close(self):
        self._pool.shutdown(wait=False, cancel_futures=True)
