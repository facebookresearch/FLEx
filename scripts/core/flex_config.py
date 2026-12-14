# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the Apache License, Version 2.0
# found in the LICENSE file in the root directory of this source tree.

"""FlexConfig: shared dataclass for the FLEx decoding path.

The contrastive-decoding work itself is done in flex_logits_processor.py via a
vLLM batch-level LogitsProcessor registered at engine init. This file only
carries the config that run_eval.py passes through to it.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass
class FlexConfig:
    """Configuration for token-level contrastive decoding.

    - lam_max: λ in `(1+λ)·clean − λ·failure_stream`. Constant for the whole run.
    - alpha: Li-et-al plausibility threshold (α≈0.1). Keep tokens with
      clean.logit >= log(alpha) + max(clean.logit).
    - max_new_tokens: hard cap on generation length per problem.
    - temperature: sampling temperature for the combined distribution.
      Independent of vLLM's own temperature: the processor writes a one-hot
      post-combine, so downstream sampling is deterministic.
    - seed: the run seed. Folded into the sampler's per-token RNG key, so
      distinct seeds give independent FLEx sampling streams.
    - top_p / top_k / min_p: nucleus / top-K / min-P filters applied to clean
      logits *before* the contrastive subtraction. Defaults = no filter.
    """
    lam_max: float = 0.5
    alpha: float = 0.1
    max_new_tokens: int = 4096
    temperature: float = 0.7
    seed: int = 42
    top_p: float = 1.0
    top_k: int = -1
    min_p: float = 0.0
    # FLEx direction. "forward" (default) = (1+λ)·clean − λ·failure_stream (Li-et-al-style;
    # promote clean, suppress the failure-filled stream). "reverse" = (1+λ)·failure_stream − λ·clean.
    direction: str = "forward"
    # What the failure-filled context carries, set from --flex_history:
    #   "accumulate" (default): every prior attempt and its feedback.
    #   "last_k":               the history_k most recent failed attempts.
    #   "random_k":             history_k failed attempts sampled per turn.
    history_mode: str = "accumulate"
    # How many failed attempts the bounded modes keep. K=0 → no failure info.
    history_k: int = 1
