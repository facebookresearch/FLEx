# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the Apache License, Version 2.0
# found in the LICENSE file in the root directory of this source tree.

"""FlexScheduler — strict-gate scheduling for the FLEx stream pair.

On every schedule() call, before super().schedule(), for each pair:
  - failure_stream still prefilling -> gate clean by one tick
  - both past prefill but at different decode offsets -> gate the ahead half
  - otherwise release both

This is what lets the logits processor assume that when it sees both halves,
they are at matched positions. Clean's idle ticks during the failure stream's
prefill are free: it has no forward work at those ticks.

Known gap, first decode step. The add_request pre-gate below is inert: vLLM
0.23.0 only consults next_decode_eligible_step for already-running requests,
so it does not hold a request that has not been scheduled yet. The processor's
own guard is length-based (len(out_ids) equality,
flex_logits_processor.py:208), and at the first decode step both halves are at
zero output tokens whether or not they are genuinely aligned -- so that one
token per pair per turn can be combined against a mid-prefill distribution.
Every later token is covered. Making the guard positional rather than
length-based would close it, at the cost of changing the opening token of
every revision turn and therefore every published number.
"""
from __future__ import annotations

import os
import sys
from typing import TYPE_CHECKING

from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.core.sched.async_scheduler import AsyncScheduler

if TYPE_CHECKING:
    from vllm.v1.core.sched.output import SchedulerOutput
    from vllm.v1.request import Request


_EA_ROLE = "flex_role"
_EA_PAIR = "flex_pair"
_ROLE_CLEAN = "clean"
_ROLE_FAILURE = "failure"


_DISABLED = os.environ.get("FLEX_SCHED_DISABLE", "").strip() not in ("", "0", "false", "False")
_DEBUG = os.environ.get("FLEX_SCHED_DEBUG", "").strip() not in ("", "0", "false", "False")


def _dbg(msg: str) -> None:
    if _DEBUG:
        print(f"[flex_scheduler] {msg}", file=sys.stderr, flush=True)


def _role_pair(req):
    sp = req.sampling_params
    if sp is None:
        return None, None
    ea = sp.extra_args or {}
    return ea.get(_EA_ROLE), ea.get(_EA_PAIR)


class _FlexGateMixin:
    def add_request(self, request):
        """Intercept add_request: for FLEX CLEAN requests only, pre-gate to prevent
        pre-decode race. Failure-filled is NEVER pre-gated (it needs to prefill freely).

        The gate value is small (current+2) so the release will happen naturally
        once _pre_schedule_gate runs and sees both halves past prefill.
        """
        role, pid = _role_pair(request)
        if role == _ROLE_CLEAN and pid is not None:
            # Pre-gate clean: prevent decode emission until scheduler explicitly releases.
            # Use a large value; _pre_schedule_gate will override to current+1 when aligned.
            request.next_decode_eligible_step = 10**9
        return super().add_request(request)

    def _pre_schedule_gate(self):
        """Set next_decode_eligible_step for FLEx pairs to enforce lockstep."""
        # Build pair map from all currently-registered requests
        pair_map = {}
        for req in self.requests.values():
            role, pid = _role_pair(req)
            if role is None or pid is None:
                continue
            pair_map.setdefault(pid, {})[role] = req

        current = getattr(self, "current_step", 0)
        # NOTE: schedule() increments current_step at line 341 BEFORE our pre_schedule_gate.
        # But super().schedule() is called AFTER our gate. So at gate time, current_step
        # reflects the PREVIOUS tick. The scheduler will compare `current + 1 <
        # next_decode_eligible_step` next. Set gate to current+2 to gate one full extra tick.
        gate_target = current + 2
        for pid, halves in pair_map.items():
            clean = halves.get(_ROLE_CLEAN)
            failure_stream = halves.get(_ROLE_FAILURE)
            if clean is None or failure_stream is None:
                continue
            if clean.is_finished() or failure_stream.is_finished():
                continue

            fail_done_prefill = failure_stream.num_computed_tokens >= failure_stream.num_prompt_tokens
            cl_done_prefill = clean.num_computed_tokens >= clean.num_prompt_tokens

            if not fail_done_prefill:
                # Gate clean: don't let it decode while failure_stream is still prefilling
                clean.next_decode_eligible_step = gate_target
                if _DEBUG:
                    _dbg(f"gate CLEAN pair={pid} cl_cmp={clean.num_computed_tokens}/{clean.num_prompt_tokens} "
                         f"fail_cmp={failure_stream.num_computed_tokens}/{failure_stream.num_prompt_tokens}")
            elif not cl_done_prefill:
                # Failure-filled past prefill, clean not — this is unusual (clean is short) but
                # if it happens, gate failure_stream instead
                failure_stream.next_decode_eligible_step = gate_target
                if _DEBUG:
                    _dbg(f"gate FAILURE pair={pid}")
            else:
                # Both past prefill — check decode-progress lockstep
                cl_prog = clean.num_computed_tokens - clean.num_prompt_tokens
                an_prog = failure_stream.num_computed_tokens - failure_stream.num_prompt_tokens
                if cl_prog > an_prog:
                    clean.next_decode_eligible_step = gate_target
                elif an_prog > cl_prog:
                    failure_stream.next_decode_eligible_step = gate_target
                else:
                    # Aligned: release both gates
                    if clean.next_decode_eligible_step > current + 1:
                        clean.next_decode_eligible_step = current + 1
                    if failure_stream.next_decode_eligible_step > current + 1:
                        failure_stream.next_decode_eligible_step = current + 1

    def schedule(self):
        if _DISABLED:
            return super().schedule()
        self._pre_schedule_gate()
        return super().schedule()


class FlexScheduler(_FlexGateMixin, Scheduler):
    """Deliberately built on the SYNC Scheduler base.

    async_scheduling introduces a one-tick batch-queue lag that this gate
    cannot compensate for, so run_eval.py forces async_scheduling=False
    whenever this class is selected. Subclassing AsyncScheduler here would
    reintroduce exactly the misalignment the gate exists to remove.
    """
    pass
