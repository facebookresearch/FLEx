# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the Apache License, Version 2.0
# found in the LICENSE file in the root directory of this source tree.

"""In-engine token-level contrastive decoding via a vLLM batch-level LogitsProcessor.

Every FLEx-paired request carries SamplingParams.extra_args = {
    "flex_role":  "clean" | "failure",
    "flex_pair":  <hashable pair id, typically (problem_idx, turn)>,
    "flex_lam":   float (clean side only),
    "flex_alpha": float (clean side only),
    "flex_temp":  float (clean side only; sampling temperature)
}

Row -> request mapping is kept in sync from BatchUpdate each step. For each
pair with both halves in the batch, `apply`:

  1) masks clean's logits to the Li-et-al alpha-plausible set
  2) combines (1+lam)*clean - lam*failure under that mask
  3) samples one token (multinomial at flex_temp, argmax if ~0), seeded
     per (pair, step)
  4) overwrites BOTH rows with a one-hot at that token, so vLLM's sampler
     picks it for both and the two KV caches advance in lockstep

Non-paired rows pass through untouched. Registered at engine init via
LLM(..., logits_processors=[FlexLogitsProcessor]).

"""
from __future__ import annotations

import math
from typing import TYPE_CHECKING

import torch

from vllm import SamplingParams
from vllm.v1.sample.logits_processor.interface import (
    BatchUpdate,
    LogitsProcessor,
    MoveDirectionality,
)

if TYPE_CHECKING:
    from vllm.config import VllmConfig


# Magic values stashed in SamplingParams.extra_args
EA_ROLE = "flex_role"
EA_PAIR = "flex_pair"
EA_LAM = "flex_lam"
EA_ALPHA = "flex_alpha"
EA_TEMP = "flex_temp"
EA_TOP_P = "flex_top_p"
EA_TOP_K = "flex_top_k"
EA_MIN_P = "flex_min_p"
EA_DIRECTION = "flex_direction"  # "forward" (default) or "reverse"
EA_SEED = "flex_seed"  # run seed, folded into the per-token sampler RNG key
ROLE_CLEAN = "clean"
ROLE_FAILURE = "failure"


def _apply_topk_topp_minp_(logits: torch.Tensor, top_k: int, top_p: float,
                            min_p: float) -> torch.Tensor:
    """Apply Top-K, Top-P (nucleus), and Min-P filters IN PLACE (returns same tensor).
    Args:
      logits: [vocab] tensor of raw logits (any dtype). Modified in place.
      top_k:  keep only top-K; -1 or 0 = disabled.
      top_p:  keep smallest set whose cumulative prob >= top_p; 1.0 = disabled.
      min_p:  keep tokens with prob >= min_p * max_prob; 0.0 = disabled.
    """
    if top_k is not None and top_k > 0 and top_k < logits.shape[-1]:
        thresh = torch.topk(logits, top_k).values[-1]
        logits.masked_fill_(logits < thresh, float("-inf"))
    if top_p is not None and 0.0 < top_p < 1.0:
        sorted_logits, sorted_idx = torch.sort(logits, descending=True)
        cum = torch.softmax(sorted_logits, dim=-1).cumsum(dim=-1)
        # Keep the smallest set with cum >= top_p (include the first that crosses)
        cutoff_mask = cum > top_p
        # Shift so we keep the first token that pushes cum past top_p
        cutoff_mask[..., 1:] = cutoff_mask[..., :-1].clone()
        cutoff_mask[..., 0] = False
        remove_idx = sorted_idx[cutoff_mask]
        logits[remove_idx] = float("-inf")
    if min_p is not None and min_p > 0.0:
        probs = torch.softmax(logits, dim=-1)
        max_p = probs.max()
        logits.masked_fill_(probs < min_p * max_p, float("-inf"))
    return logits


class FlexLogitsProcessor(LogitsProcessor):
    """Batch-level processor that performs token-level contrastive decoding
    across paired (clean, failure_stream) requests inside a single vLLM forward pass.
    """

    def __init__(self, vllm_config: "VllmConfig", device: torch.device,
                 is_pin_memory: bool):
        self.device = device
        # batch_index -> dict of settings
        self._row_info: dict[int, dict] = {}
        # step counter per pair, for deterministic per-step sampling seeds
        self._step: dict[object, int] = {}
        # Optional skip diagnostics: counts applies vs misalignment skips per
        # pair, written only when FLEX_INSTRUMENT_PATH is set.
        import os
        self._instrument_path = os.environ.get("FLEX_INSTRUMENT_PATH")
        if self._instrument_path:
            # pair_id -> {"skip": int, "apply": int, "first_seen_step": int}
            self._skip_counts: dict[object, dict] = {}
            # Register atexit dumper so counts survive vLLM shutdown.
            import atexit, json as _json
            def _dump():
                try:
                    payload = {str(k): v for k, v in self._skip_counts.items()}
                    total_skip = sum(v["skip"] for v in payload.values())
                    total_apply = sum(v["apply"] for v in payload.values())
                    n_pairs = len(payload)
                    payload["_summary_"] = {
                        "n_pairs": n_pairs,
                        "total_skip": total_skip,
                        "total_apply": total_apply,
                        "skip_fraction": (total_skip / (total_skip + total_apply)) if (total_skip + total_apply) > 0 else 0.0,
                    }
                    with open(self._instrument_path, "w") as f:
                        _json.dump(payload, f, indent=2)
                except Exception as e:
                    print(f"[flex_instrument] dump failed: {e}", flush=True)
            atexit.register(_dump)

    def is_argmax_invariant(self) -> bool:
        # We modify logits in a way that DOES change argmax (that's the point).
        return False

    # --- state plumbing ---

    def update_state(self, batch_update: BatchUpdate | None):
        if batch_update is None:
            return
        # Order: removed -> added -> moved (per the interface docstring)
        for idx in batch_update.removed:
            self._row_info.pop(idx, None)
        for entry in batch_update.added:
            # entry = (index, params, prompt_tok_ids, output_tok_ids). The last is a
            # LIVE reference to the growing output list, so len() gives tokens decoded
            # so far -- used below to detect prefill-vs-decode misalignment.
            idx, params, _, output_tok_ids = entry
            ea = getattr(params, "extra_args", None) or {}
            role = ea.get(EA_ROLE)
            if role is None:
                # Not a FLEx request; remove any stale mapping at this index.
                self._row_info.pop(idx, None)
                continue
            self._row_info[idx] = {
                "role": role,
                "pair_id": ea.get(EA_PAIR),
                "lam": float(ea.get(EA_LAM, 0.0)),
                "alpha": float(ea.get(EA_ALPHA, 0.1)),
                "temp": float(ea.get(EA_TEMP, 0.7)),
                "top_p": float(ea.get(EA_TOP_P, 1.0)),
                "top_k": int(ea.get(EA_TOP_K, -1)),
                "min_p": float(ea.get(EA_MIN_P, 0.0)),
                "direction": str(ea.get(EA_DIRECTION, "forward")),
                "seed": int(ea.get(EA_SEED, 0)),
                "out_ids": output_tok_ids,
            }
        for adx, bdx, direct in batch_update.moved:
            a = self._row_info.pop(adx, None)
            b = self._row_info.pop(bdx, None)
            if direct == MoveDirectionality.SWAP:
                if a is not None: self._row_info[bdx] = a
                if b is not None: self._row_info[adx] = b
            else:  # UNIDIRECTIONAL: a -> b
                if a is not None: self._row_info[bdx] = a

    # --- the actual FLEx operation ---

    def apply(self, logits: torch.Tensor) -> torch.Tensor:
        if not self._row_info:
            return logits

        # Pair up rows currently in the batch by pair_id
        pairs: dict[object, dict[str, dict]] = {}
        for idx, info in self._row_info.items():
            entry = dict(info)
            entry["idx"] = idx
            pairs.setdefault(info["pair_id"], {})[info["role"]] = entry

        for pair_id, halves in pairs.items():
            clean = halves.get(ROLE_CLEAN)
            failure_stream = halves.get(ROLE_FAILURE)
            if clean is None or failure_stream is None:
                # Only one half in the batch: pass through untouched and let
                # vLLM's default sampler emit from the raw distribution.
                if self._instrument_path and (clean is not None or failure_stream is not None):
                    which = "clean_solo" if clean is not None else "failure_solo"
                    pid = (clean or failure_stream)["pair_id"]
                    rec = self._skip_counts.setdefault(pid, {"skip": 0, "apply": 0,
                                                              "n_clean_out": [], "n_anch_out": [],
                                                              "clean_solo": 0, "failure_solo": 0})
                    rec[which] = rec.get(which, 0) + 1
                continue
            # Skip FLEx when the paired rows sit at different output positions --
            # typically failure_stream mid-prefill-chunk while clean already decodes,
            # since its prompt is longer. vLLM then emits logits[an_idx] as a
            # mid-prompt distribution, not a next-token one, and combining it would
            # corrupt clean. FLEx resumes once the lengths re-align.
            if len(clean["out_ids"]) != len(failure_stream["out_ids"]):
                if self._instrument_path:
                    rec = self._skip_counts.setdefault(pair_id, {"skip": 0, "apply": 0,
                                                                 "n_clean_out": [], "n_anch_out": []})
                    rec["skip"] += 1
                    rec["n_clean_out"].append(len(clean["out_ids"]))
                    rec["n_anch_out"].append(len(failure_stream["out_ids"]))
                continue
            if self._instrument_path:
                rec = self._skip_counts.setdefault(pair_id, {"skip": 0, "apply": 0,
                                                             "n_clean_out": [], "n_anch_out": []})
                rec["apply"] += 1
            cl_idx = clean["idx"]
            an_idx = failure_stream["idx"]
            lam = clean["lam"]
            alpha = clean["alpha"]
            temp = clean["temp"]
            top_p = clean["top_p"]
            top_k = clean["top_k"]
            min_p = clean["min_p"]
            direction = clean.get("direction", "forward")

            # boost_logits is the side being promoted, suppress_logits the side
            # subtracted; "reverse" swaps which is which.
            if direction == "reverse":
                boost_logits = logits[an_idx].clone()
                suppress_logits = logits[cl_idx]
            else:  # forward
                boost_logits = logits[cl_idx].clone()
                suppress_logits = logits[an_idx]

            # 1a) TopK/TopP/MinP on the boosted side (a clone, so no partial
            #     state is written back before combining).
            _apply_topk_topp_minp_(boost_logits, top_k, top_p, min_p)

            # 1b) Li-et-al plausibility mask (α). α<=0 disables it; handled
            #     explicitly because math.log(0) raises.
            if alpha <= 0.0:
                keep = torch.ones_like(boost_logits, dtype=torch.bool)
            else:
                g_max = boost_logits.max()
                cutoff = math.log(alpha) + float(g_max)
                keep = boost_logits >= cutoff

            # 2) Contrastive combine, masked.
            combined = (1.0 + lam) * boost_logits - lam * suppress_logits
            neg_inf = torch.tensor(float("-inf"), device=combined.device,
                                   dtype=combined.dtype)
            combined = torch.where(keep, combined, neg_inf)

            # 3) Sample (or argmax if temperature ~ 0)
            if temp <= 1e-6:
                tok = int(combined.argmax())
            else:
                step = self._step.get(pair_id, 0)
                self._step[pair_id] = step + 1
                # Deterministic per-step seed via blake2b, which is independent of
                # PYTHONHASHSEED. The run seed is folded in so --seed varies the
                # FLEx sampling stream, not just the baselines.
                import hashlib
                key = f"{pair_id}|{step}|{clean.get('seed', 0)}".encode()
                seed_int = int.from_bytes(hashlib.blake2b(key, digest_size=4).digest(), "big") % (2**31 - 1)
                gen = torch.Generator(device=combined.device)
                gen.manual_seed(seed_int)
                probs = torch.softmax(combined / temp, dim=-1)
                tok = int(torch.multinomial(probs, 1, generator=gen).item())

            # 4) Overwrite BOTH rows with a one-hot peak
            one_hot = torch.full_like(logits[cl_idx], float("-inf"))
            one_hot[tok] = 0.0
            logits[cl_idx] = one_hot
            logits[an_idx] = one_hot

        return logits
