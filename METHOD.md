# How FLEx works

## The problem

Give a model `k` attempts at a problem and there are two obvious ways to spend
them. **pass@k** draws `k` independent samples. **rev@k** runs one chain, showing
the model each failed attempt and asking it to try again.

Revision ought to win — it sees strictly more information. In practice it
usually loses: conditioning on your own wrong answer is a strong attractor, so
later turns reproduce the failed attempt's structure instead of exploring.
FLEx keeps the information and discards the attractor.

## The method

Run two contexts per turn against the same model:

- **clean context** `H_c = x` — the problem alone, **fixed** for the whole run.
  It never accumulates history, so every turn reads as a fresh solve.
- **failure-filled context** `H_f = [x; y⁽¹⁾; f⁽¹⁾; …; y⁽ᵗ⁾; f⁽ᵗ⁾]` — the same
  opener plus every prior attempt `y` and the feedback `f` it earned.

At each decoding step, combine their logits and sample from the result:

```
z = (1 + λ)·z_c − λ·z_f        restricted to   V = { v : z_c(v) ≥ log α + max z_c }
```

`V` is the α-plausibility set of Li et al. (2023): without it, extrapolation
pushes probability into the tail and produces degenerate text.

Read the combine as extrapolation along the line through the two distributions.
At `λ = 0` it is the clean context alone — one draw of pass@k. As `λ` grows it
moves *away* from the failure-filled context, suppressing whatever that context
makes more likely than a fresh attempt would: the tokens leading back to the
previous answer. The failures steer without being imitated.

## Direction

`--flex_direction` picks which distribution to move away from, and the right
choice depends on which baseline is stronger:

| regime | stronger baseline | direction | effect |
|---|---|---|---|
| everything else | `pass@k` | `forward` | promotes the clean context |
| **Qwen3** on code with execution feedback | `rev@k` | `reverse` | promotes the failure-filled context |

Qwen3 on code with execution feedback is the one special case we found: there
the failure-filled context is the better distribution, and reversing the
direction boosts performance instead. granite-3.3 and Ministral-3 on the same
eval are better `forward`, as is everything else — that is the default.

## Implementation

Both contexts are ordinary in-flight requests inside a **single** vLLM engine,
not two engines or two passes. Two components make that work:

**`flex_logits_processor.py`** — a batch-level `LogitsProcessor`. It tracks
which rows of the running batch belong to which `(clean, failure-filled)` pair,
and on each step rewrites the clean row's logits with the combined `z`. The
failure-filled row is generated but its samples are discarded; it exists to
supply `z_f`.

**`flex_scheduler.py`** — a scheduler subclass. The processor can only combine
rows at the *same* decode position in the *same* step, and vLLM will not arrange
that: the failure-filled prompt is longer, so chunked prefill lets the clean
stream run ahead and decode uncontrasted. The scheduler gates whichever half
drifts ahead. Without it ~47% of combines misalign at turn 1, rising to ~99.9%
by turn 5 — the method silently degenerates into plain sampling. Async
scheduling is disabled for the same reason.

One gap remains: the alignment check is length-based, so the *first* decode
step of each turn is unguarded and may combine against a mid-prefill
distribution. It is one token per pair per turn; every later token is covered.
See the docstring in `flex_scheduler.py`.

Cost is one forward pass over two sequences per turn, not two separate decodes.

## Long chains

Past `k = 8` the accumulated history overflows the context window. Both arms
need truncation and the comparison is only fair if both get it: `--flex_history`
for the failure-filled context, `--rev_history` for the rev@k baseline;
`random_k` keeps a random subset of `K`. Sweeping `K` doubles as the ablation
measuring how many prior failures the contrast needs.

## Version sensitivity

Both components subclass vLLM v1-engine internals with no stability guarantee:
`LogitsProcessor` / `BatchUpdate` for the combine, and `Scheduler` /
`AsyncScheduler` / `Request.next_decode_eligible_step` for the gate.
`requirements.txt` pins `vllm==0.23.0` for that reason.

A version bump does not fail cleanly. If the gating hook moves, the subclass
still imports and runs while no longer holding the two streams together, and
FLEx quietly becomes ordinary sampling with plausible-looking output.

## References

Li et al. (2023), *Contrastive Decoding: Open-ended Text Generation as
Optimization*, ACL 2023, [arXiv:2210.15097](https://arxiv.org/abs/2210.15097)
— the α-plausibility mask.

O'Brien & Lewis (2023), *Contrastive Decoding Improves Reasoning in Large
Language Models*, [arXiv:2309.09117](https://arxiv.org/abs/2309.09117) — the
`(1 + λ)·z_c − λ·z_f` extrapolation form the combine above uses.
