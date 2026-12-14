# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the Apache License, Version 2.0
# found in the LICENSE file in the root directory of this source tree.

"""FlexScheduler — keeps the two FLEx streams at the same decode position.

The combine is only meaningful if both halves are decoding the same token
index. They are not symmetric: the failure-filled prompt is longer, so chunked
prefill lets clean run ahead and decode against a mid-prefill distribution.
Before every super().schedule(), for each pair:

  - failure still prefilling          -> gate clean
  - both past prefill, offsets differ -> gate whichever is ahead
  - aligned                           -> release both

Gating costs nothing: a held stream has no forward work at that tick.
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
        """Hold clean from the moment it is registered, in case it is scheduled
        before its partner exists. _pre_schedule_gate releases it once both
        halves are past prefill."""
        role, pid = _role_pair(request)
        if role == _ROLE_CLEAN and pid is not None:
            request.next_decode_eligible_step = 10**9
        return super().add_request(request)

    def _pre_schedule_gate(self):
        """Set next_decode_eligible_step for FLEx pairs to enforce lockstep."""
        pair_map = {}
        for req in self.requests.values():
            role, pid = _role_pair(req)
            if role is None or pid is None:
                continue
            pair_map.setdefault(pid, {})[role] = req

        current = getattr(self, "current_step", 0)
        # current_step is still the previous tick here, and vLLM will compare
        # current + 1 against this, so +2 holds for one full tick.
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
                clean.next_decode_eligible_step = gate_target
                if _DEBUG:
                    _dbg(f"gate CLEAN pair={pid} cl_cmp={clean.num_computed_tokens}/{clean.num_prompt_tokens} "
                         f"fail_cmp={failure_stream.num_computed_tokens}/{failure_stream.num_prompt_tokens}")
            elif not cl_done_prefill:
                failure_stream.next_decode_eligible_step = gate_target
                if _DEBUG:
                    _dbg(f"gate FAILURE pair={pid}")
            else:
                cl_prog = clean.num_computed_tokens - clean.num_prompt_tokens
                an_prog = failure_stream.num_computed_tokens - failure_stream.num_prompt_tokens
                if cl_prog > an_prog:
                    clean.next_decode_eligible_step = gate_target
                elif an_prog > cl_prog:
                    failure_stream.next_decode_eligible_step = gate_target
                else:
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
