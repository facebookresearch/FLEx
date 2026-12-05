# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the Apache License, Version 2.0
# found in the LICENSE file in the root directory of this source tree.

"""Single source of truth for result directory naming.

Every knob that changes the produced accuracies MUST appear in the directory
suffix built here. That invariant is what stops a new run silently overwriting
a baseline it is meant to be compared against.

    {out_root}/{model}/{eval}/temp{T}/{mode_dir()}/summary.json

    pass8_mt16384_yarn4_flexeng
    rev8_mt8192_yarn2_flexeng
    flex8_lam0.8_alpha0.001_mt16384_yarn4

Suffix order is relied upon elsewhere: the problem-shard tag is an INFIX,
emitted before the trailing engine/ablation flags, so a shard directory is
`<core>_shard0of8_flexeng`, not `<core>_flexeng_shard0of8`. Appending it to
the full run name yields a directory that never matches, which silently
disables resume.
"""
from __future__ import annotations


def sampling_suffix(top_p: float | None, top_k: int | None, min_p: float | None) -> str:
    """Suffix for non-default sampling. Empty when all are at their defaults.
    Defaults: top_p=1.0, top_k=-1 or None, min_p=0.0.
    """
    parts = []
    if top_p is not None and abs(top_p - 1.0) > 1e-9:
        parts.append(f"topp{top_p:g}")
    if top_k is not None and top_k > 0:
        parts.append(f"topk{top_k}")
    if min_p is not None and min_p > 0.0:
        parts.append(f"minp{min_p:g}")
    return ("_" + "_".join(parts)) if parts else ""


def mode_dir(
    mode: str,
    *,
    thinking: bool = False,
    flex_lambda: float | None = None,
    flex_alpha: float | None = None,
    flex_direction: str | None = None,
    flex_history: str | None = None,
    flex_history_k: int | None = None,
    rev_history: str | None = None,
    rev_history_k: int | None = None,
    force_flex_engine: bool = False,
    top_p: float | None = None,
    top_k: int | None = None,
    min_p: float | None = None,
    seed: int | None = None,
    max_tokens: int | None = None,
    rope_scaling_factor: float | None = None,
    problem_shard: str | None = None,
) -> str:
    """Compute the mode-directory name (the last path segment before summary.json)."""
    name = mode
    if thinking:
        name += "_thinking"

    if mode == "flex8":
        if flex_lambda is not None:
            name += f"_lam{flex_lambda:g}"
        if flex_alpha is not None:
            name += f"_alpha{flex_alpha:g}"

    name += sampling_suffix(top_p, top_k, min_p)

    # Seed only when non-default, so single-seed runs stay unqualified.
    if seed is not None and seed != 42:
        name += f"_seed{seed}"

    # max_tokens: default is 8192 for pass8, 4096 otherwise.
    if max_tokens is not None:
        default_mt = 8192 if mode == "pass8" else 4096
        if max_tokens != default_mt:
            name += f"_mt{max_tokens}"

    # YaRN rope scaling changes the logits, so scaled and unscaled runs must not
    # share a directory.
    if rope_scaling_factor is not None:
        name += f"_yarn{rope_scaling_factor:g}"

    # Truncation of the failure-filled context (FLEx) and of the revision
    # context (rev8). Required past k=8, where accumulating every prior attempt
    # overflows the context window; `flex_history` doubles as the K-ablation axis.
    if flex_history is not None and flex_history != "accumulate":
        name += f"_flexhist{flex_history}"
        if flex_history_k is not None:
            name += f"K{flex_history_k}"
    if rev_history is not None and rev_history != "accumulate":
        name += f"_revhist{rev_history}"
        if rev_history_k is not None:
            name += f"K{rev_history_k}"

    # Reverse contrast: extrapolate away from the clean context instead. Only
    # encoded when non-default.
    if flex_direction is not None and flex_direction != "forward":
        name += "_reverse"


    # Shard tag is an INFIX — see the module docstring.
    if problem_shard is not None and problem_shard != "1/1":
        i, n = problem_shard.split("/")
        if int(n) > 1:
            name += f"_shard{i}of{n}"

    # Baselines run on the FLEx engine. Default-engine and FLEx-engine baselines
    # produce different samples, so they must not share a directory.
    if force_flex_engine:
        name += "_flexeng"

    return name


def run_signature(
    *,
    model_name: str,
    eval_name: str,
    temp: float,
    mode: str,
    k: int,
    thinking: bool = False,
    flex_lambda: float | None = None,
    flex_alpha: float | None = None,
    flex_direction: str | None = None,
    flex_history: str | None = None,
    flex_history_k: int | None = None,
    rev_history: str | None = None,
    rev_history_k: int | None = None,
    force_flex_engine: bool = False,
    top_p: float | None = None,
    top_k: int | None = None,
    min_p: float | None = None,
    max_tokens: int | None = None,
    max_model_len: int | None = None,
    seed: int | None = None,
    rope_scaling_factor: float | None = None,
    problem_shard: str | None = None,
) -> dict:
    """Canonical run signature written to config.json beside summary.json.

    run_eval.py refuses to write into a directory whose existing config.json
    disagrees with this. That is the guardrail catching naming collisions
    before any compute is spent.
    """
    return {
        "model_name": model_name,
        "eval": eval_name,
        "temp": temp,
        "mode": mode,
        "k": k,
        "thinking": thinking,
        "flex_lambda": flex_lambda,
        "flex_alpha": flex_alpha,
        "flex_direction": flex_direction,
        "flex_history": flex_history,
        "flex_history_k": flex_history_k,
        "rev_history": rev_history,
        "rev_history_k": rev_history_k,
        "force_flex_engine": force_flex_engine,
        "top_p": top_p,
        "top_k": top_k,
        "min_p": min_p,
        "max_tokens": max_tokens,
        "max_model_len": max_model_len,
        "seed": seed,
        "rope_scaling_factor": rope_scaling_factor,
        "problem_shard": problem_shard,
    }
