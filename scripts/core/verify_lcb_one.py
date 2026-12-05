# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the Apache License, Version 2.0
# found in the LICENSE file in the root directory of this source tree.

"""Subprocess-isolated code verifier CLI.

Usage:
    echo '{"gold":"<json>","gen":"<text>"}' | python verify_lcb_one.py [--timeout 6]
    -> {"passed": true/false, "metadata": {...}} on stdout

Called via subprocess.run from CodeVerifyPool, which isolates LCB's
multiprocessing.Process + signal.SIGALRM from vLLM's asyncio loop.

WARNING: THIS IS NOT A SECURITY SANDBOX. It runs model-generated Python as the
invoking user, with that user's filesystem, credentials and network. Upstream
LiveCodeBench's reliability_guard() nulls a few names but leaves open(),
pathlib and socket intact. Run code evaluations in a container or a throwaway
VM with no credentials mounted.

The limits below guard against pathological resource use, not hostile code:
  1. PR_SET_PDEATHSIG(SIGKILL) -- die with the parent rather than orphan onto
     PID 1. Cleared on fork, so grandchildren are reaped by os.killpg in
     verify_pool_lcb.py instead.
  2. RLIMIT_AS = 8 GB -- MemoryError rather than eating the node. Inherited.
  3. RLIMIT_CPU = 60 s -- fires even if the wall-clock timeout misses.
     Inherited.
"""
from __future__ import annotations
import ctypes, json, os, resource, signal, sys, argparse


def install_self_defense(mem_bytes: int = 8 * 1024**3, cpu_sec: int = 60):
    """Enable die-on-parent + memory cap + CPU cap. Best-effort; log if any fails."""
    # 1. Die if parent dies (Linux-only via prctl).
    try:
        libc = ctypes.CDLL("libc.so.6", use_errno=True)
        PR_SET_PDEATHSIG = 1
        r = libc.prctl(PR_SET_PDEATHSIG, signal.SIGKILL, 0, 0, 0)
        if r != 0:
            print(f"[verify] prctl PR_SET_PDEATHSIG returned {r}", file=sys.stderr)
    except Exception as e:
        print(f"[verify] prctl failed: {e}", file=sys.stderr)
    # 2. Cap virtual address space.
    try:
        resource.setrlimit(resource.RLIMIT_AS, (mem_bytes, mem_bytes))
    except Exception as e:
        print(f"[verify] RLIMIT_AS failed: {e}", file=sys.stderr)
    # 3. Cap CPU seconds.
    try:
        resource.setrlimit(resource.RLIMIT_CPU, (cpu_sec, cpu_sec))
    except Exception as e:
        print(f"[verify] RLIMIT_CPU failed: {e}", file=sys.stderr)


def main():
    install_self_defense()
    ap = argparse.ArgumentParser()
    ap.add_argument("--timeout", type=int, default=6)
    args = ap.parse_args()
    inp = json.loads(sys.stdin.read())
    from lcb_verify import verify_code
    try:
        passed, md = verify_code(inp["gold"], inp["gen"], timeout=args.timeout)
    except MemoryError as e:
        # RLIMIT_AS was hit while the verifier itself allocated (rare) —
        # classify as runtime error so the model sees an informative feedback.
        passed = False
        md = {"error_code": -4, "error": f"verifier MemoryError (self-defense RLIMIT_AS): {e}",
              "inputs": "", "output": "", "expected": ""}
    print(json.dumps({"passed": passed, "metadata": md}))


if __name__ == "__main__":
    main()

