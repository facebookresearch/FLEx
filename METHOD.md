# How FLEx works

## The problem

Give a model `k` attempts at a problem and there are two obvious ways to spend
them. **pass@k** draws `k` independent samples. **rev@k** runs one chain, showing
the model each failed attempt and asking it to try again.

Sequential revision ought to win — it sees strictly more information. In
practice it usually loses, because conditioning on your own wrong answer is a
strong attractor: the model rereads its failed attempt and reproduces its
structure, so later turns explore less than fresh draws would.

FLEx keeps the information and discards the attractor.

## The method

Run two contexts per turn against the same model:

- **clean context** `H_c = x` — the problem alone, **fixed** for the whole run.
  It never accumulates history, so every turn reads as a fresh solve.
- **failure-filled context** `H_f = [x; y⁽¹⁾; f⁽¹⁾; …; y⁽ᵗ⁾; f⁽ᵗ⁾]` — the same
  opener plus every prior attempt `y` and the verdict `f` it earned.

At each decoding step, combine their logits and sample from the result:

```
z = (1 + λ)·z_c − λ·z_f        restricted to   V = { v : z_c(v) ≥ log α + max z_c }
```

`V` is the α-plausibility set of Li et al. (2023): without it, extrapolation
pushes probability into the tail and produces degenerate text.

Read the combine as extrapolation along the line through the two
distributions. At `λ = 0` it is the clean context alone — exactly one draw of
pass@k. As `λ` grows it moves *away* from the failure-filled context, past the
clean one. What gets suppressed is whatever the failure-filled context makes
*more* likely than a fresh attempt would — that is, the tokens that lead back
to the previous answer. The failures steer without being imitated.

## Direction

`--flex_direction` picks which distribution to move away from, and the right
choice depends on which baseline is stronger:

| regime | stronger baseline | direction | effect |
|---|---|---|---|
| math, instruction-following | `pass@k` | `forward` | promotes the clean context |
| code with execution feedback | `rev@k` | `reverse` | promotes the failure-filled context |

This is a finding, not a tuning detail. When feedback is rich enough that
revision genuinely beats independent sampling — a failing test case says
something a bare "wrong" does not — the failure-filled context is the better
distribution, and the contrast should run the other way.

## Implementation

Both contexts are ordinary in-flight requests inside a **single** vLLM engine,
not two engines or two passes. Two components make that work:

**`flex_logits_processor.py`** — a batch-level `LogitsProcessor`. It tracks
which rows of the running batch belong to which `(clean, failure-filled)` pair,
and on each step rewrites the clean row's logits with the combined `z`. The
failure-filled row is generated but its samples are discarded; it exists to
supply `z_f`.

**`flex_scheduler.py`** — a scheduler subclass. The processor can only combine two
rows that are at the *same* decode position in the *same* step, and vLLM will
not arrange that on its own: the failure-filled prompt is much longer, so
chunked prefill lets the clean stream run ahead and decode uncontrasted. The
scheduler gates the clean stream while its partner is still prefilling, then
re-gates whichever half drifts ahead.

Without the gate, ~47% of combines fire one token out of alignment at turn 1,
rising to ~99.9% by turn 5 — the method silently degenerates into plain
sampling. Async scheduling is disabled for the same reason: the batch-queue lag
reintroduces the offset the gate exists to remove.

Cost is therefore one forward pass over two sequences per turn, rather than two
separate decodes.

## Cost

FLEx is not free. Against `pass@8` at 4B, a measured run costs roughly:

| metric | ratio |
|---|---|
| weights-only FLOPs | ~3.4× |
| attention-inclusive FLOPs | ~4.8× |
| bytes moved | ~13× |
| wall-clock | ~18× |

The gap between FLOPs and wall-clock is not inefficiency to be engineered away.
Decode attention runs at about 4 FLOPs per byte against an A100's ~156, so the
twin-context stream is bound by KV-cache bandwidth, not compute. The
failure-filled context is long and grows every turn, and its KV must be read at
every step.

## Long chains

Past `k = 8`, accumulating every prior attempt overflows the context window.
Both arms need truncation, and the comparison is only fair if both get it:
`--flex_history` for the failure-filled context, `--rev_history` for the rev@k
baseline. `random_k` keeps a random subset of `K` prior attempts.

`--flex_history` doubles as an ablation axis: sweeping `K` measures how many
prior failures the contrast actually needs.

## Version sensitivity

Both components subclass vLLM v1-engine internals that carry no stability
guarantee: the `LogitsProcessor` interface and `BatchUpdate` for the combine,
and `Scheduler` / `AsyncScheduler` / `Request.next_decode_eligible_step` for
the gate. `requirements.txt` pins `vllm==0.23.0` exactly for that reason.

The failure mode on a version bump is not a clean error. If the gating hook
moves or changes semantics, the scheduler subclass can still import and run
while no longer holding the two streams together — and FLEx quietly becomes
ordinary sampling, with no exception and plausible-looking output. Re-check
those symbols before moving.

## References

Li et al. (2023), *Contrastive Decoding: Open-ended Text Generation as
Optimization* — the α-plausibility mask.
