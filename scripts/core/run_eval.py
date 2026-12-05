# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the Apache License, Version 2.0
# found in the LICENSE file in the root directory of this source tree.

"""Run pass@k, rev@k or FLEx on one (model, eval, temperature, mode).

Writes one JSONL record per (problem, turn) -- prompt, response, extracted
answer, correctness, timing -- plus a summary.json of aggregate metrics:

  {out_root}/{model}/{eval}/temp{T}/{mode}/{raw.jsonl,summary.json}

Modes:
  pass8: k independent samples per problem (vllm n=k).
  rev8:  sequential. Turn 0 is a fresh attempt; turns 1..k-1 are each
         prepended with a feedback naming the previous wrong answer, and stop
         early once a turn is correct. History is carried as multi-turn chat
         rather than KV-cache continuation -- equivalent at this n.
  flex8: rev8's pairing, with the contrastive combine applied at sampling.
"""
from __future__ import annotations
import os as _os
FLEX_ROOT = _os.environ.get("FLEX_ROOT") or _os.path.dirname(_os.path.dirname(
    _os.path.dirname(_os.path.abspath(__file__))))

import argparse
import json
import os
import re
import sys
import time
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
from paths import DATA_DIR, RESULTS_ROOT  # noqa: E402
from verify_pool import VerifyPool  # noqa: E402


# Deprecated eval tokens -> canonical. `imobench2` was the pre-release name for
# IMO-AnswerBench; it is still accepted so that result directories written
# under the old token keep resolving. The token the caller passes is what ends
# up in the output path, so an old name also resumes an old run.
EVAL_ALIASES = {"imobench2": "imo_answerbench"}


def load_problems(eval_name: str) -> list[dict]:
    stem = EVAL_ALIASES.get(eval_name, eval_name)
    if stem not in {
        "aime25", "aime26", "hmmt26",
        "imo_answerbench", "livecodebench_v6_1055", "ifbench_test",
    }:
        raise KeyError(eval_name)
    path = str(DATA_DIR / f"{stem}.jsonl")
    if not os.path.exists(path):
        # Fall back to a data file still carrying the deprecated name.
        legacy = next(
            (str(DATA_DIR / f"{old}.jsonl")
             for old, new in EVAL_ALIASES.items()
             if new == stem and os.path.exists(DATA_DIR / f"{old}.jsonl")),
            None,
        )
        if legacy is None:
            raise FileNotFoundError(
                f"{eval_name}: {path} not found. Build it with scripts/data_prep/ "
                f"(see REPRODUCE.md), or point DATA_DIR at an existing copy."
            )
        path = legacy
    out = []
    with open(path) as f:
        for line in f:
            if line.strip():
                out.append(json.loads(line))
    return out


SYSTEM_PROMPT = "You are a helpful assistant."
USER_SUFFIX = " Please reason step by step, and put your final answer within \\boxed{}."
LCB_USER_SUFFIX = " Put your final complete solution in the last ```python fenced block of your response, and any other code snippets in plain ``` fenced blocks."

# LCB eval names ship self-contained code-format prompts; they get a suffix telling
# the model that its final answer is the LAST ```python block (mirrors math's
# \\boxed{} convention). Older LCB runs used the empty suffix; this changes behavior.
_EVAL_NAME = None
_CODE_FEEDBACK_MODE = "generic"  # LCB only: "generic" | "execution"
_IF_FEEDBACK_MODE = "generic"    # IFBench only: "generic" | "which_failed"
def _user_suffix() -> str:
    if _EVAL_NAME and _EVAL_NAME.startswith("livecodebench"):
        return LCB_USER_SUFFIX
    if _EVAL_NAME == "ifbench_test":
        return ""
    return USER_SUFFIX


# Global set by main() once from CLI; propagated to every apply_chat_template.


def _apply_ct(tok, msgs, *, enable_thinking: bool = False):
    """apply_chat_template wrapper that threads enable_thinking (Qwen3).
    Unknown kwargs are silently ignored by Jinja."""
    return tok.apply_chat_template(
        msgs, tokenize=False, add_generation_prompt=True,
        enable_thinking=enable_thinking,
    )


# --- BOS-duplication guard on str prompts -----------------------------------
#
# apply_chat_template() renders a STRING already containing BOS for some
# families (Ministral-3 emits "<s>"), and vLLM tokenizes str prompts with
# add_special_tokens=True, so the model sees <s><s>[SYSTEM_PROMPT]...
#
# This is not cosmetic: run_flex mixes encodings -- turn 0 goes through
# llm.generate(<str>) (double BOS), turns >= 1 through TokensPrompt (single) --
# while its pass8/rev8 baselines use the str path on every turn. On an affected
# family the FLEx arm and its own baseline therefore sample from different
# conditionals even at lambda = 0, where FLEx must reduce to pass@k exactly.
#
# Fixed by disabling add_special_tokens for str prompts, making the two paths
# byte-identical. A no-op for Qwen3 and granite-3.3, which tokenize the same
# either way. --legacy_double_bos restores the old behaviour.
_ADD_SPECIAL_TOKENS = False   # overwritten from --legacy_double_bos in main()


def _gen(llm, prompts, sp, **kw):
    """llm.generate() wrapper that pins tokenization of str prompts.

    TokensPrompt inputs are passed straight through (they carry ids already).
    """
    if prompts and isinstance(prompts[0], str):
        kw.setdefault("tokenization_kwargs",
                      {"add_special_tokens": _ADD_SPECIAL_TOKENS})
    return llm.generate(prompts, sp, **kw)


def _bos_would_duplicate(tok) -> bool:
    """True iff this tokenizer prepends an extra special token to an already
    rendered chat template (i.e. the family is affected by the guard above).

    Also checks the assumption the fix rests on -- that the extra token is a
    DUPLICATE. A checkpoint relying on the tokenizer to supply a BOS its template
    omits would have it stripped rather than de-duplicated, so warn loudly.
    """
    try:
        probe = _apply_ct(tok, [{"role": "system", "content": SYSTEM_PROMPT},
                                {"role": "user", "content": "probe"}])
        with_s = tok.encode(probe, add_special_tokens=True)
        without = tok.encode(probe, add_special_tokens=False)
        if with_s == without:
            return False
        extra = with_s[:len(with_s) - len(without)]
        if not (without and extra and without[0] == extra[-1]):
            print("[run_eval] WARNING: tokenizer adds special token(s) "
                  f"{extra} that are NOT already present at the head of the rendered "
                  f"template (template head={without[:3]}). The BOS-duplication fix would "
                  "REMOVE a needed token here, not de-duplicate one. Re-run with "
                  "--legacy_double_bos and investigate before trusting this run.",
                  flush=True)
        return True
    except Exception:
        return False


def _tokenizer_drops_whitespace(tok) -> str | None:
    """Detect a tokenizer whose pre-tokenizer regex destroys whitespace.

    Some Mistral-format repos ship a tokenizer_config.json combining
    tokenizer_class=LlamaTokenizerFast with the known-bad Mistral regex. Every
    leading space is dropped:

        ['Find', 'all', '$', 'N', '$', 'such', 'that', '$x']     broken
        ['Find', ' all', ' $', 'N', '$', ' such', ' that', ' $']  correct

    which shifts token counts by roughly 5-15%. Returns a description when
    broken, else None.
    """
    probe = "Find all $N$ such that $x$ holds."
    try:
        ids = tok.encode(probe, add_special_tokens=False)
        pieces = [tok.decode([i]) for i in ids]
        if "".join(pieces).replace("\u2581", " ") != probe and " " not in "".join(pieces):
            return f"round-trip lost all spaces: {pieces[:8]}"
        if not any(pc.startswith((" ", "\u0120", "\u2581")) for pc in pieces):
            return f"no token carries a leading space: {pieces[:8]}"
    except Exception:
        return None
    return None


def _nonempty(text) -> str:
    """The same non-empty guarantee as _history_content, for assistant turns carried
    forward VERBATIM rather than re-derived from a fresh completion.

    _history_content() covers the sites that build a history entry from a new
    generation. It does not cover the sites that replay a stored trace, where
    last_trace can still be blank -- which on a Mistral template raises
    TemplateError and kills the run.
    """
    return text if (text or "").strip() else " "


def _history_content(text: str, ans) -> str:
    """The assistant turn to carry forward in a revision history. Guaranteed NON-EMPTY.

    The CoT is stripped rather than left in place: on a truncated generation the
    <think> block can be the entire response, and carrying it forward overflows
    the context a turn or two later.

    The non-empty guarantee is not cosmetic -- Mistral-family chat templates raise
    jinja2 TemplateError on an empty assistant turn, killing the whole run. The
    filler is a single space rather than something like "(no answer)": it satisfies
    the template's truthiness check while injecting as close to nothing as possible
    into the next turn's prompt.
    """
    if "</think>" in text:
        text = text.split("</think>", 1)[1].lstrip("\n")
    elif "<think>" in text:
        text = f"\\boxed{{{ans}}}" if ans else ""
    return text if text.strip() else " "


def _render_history_for_next_turn(tok, msgs_with_prior_assistant_and_feedback,
                                    *, enable_thinking: bool = False) -> str:
    """Render a chat history ending in [..., assistant_prior, user_feedback].

    `msgs` is the standard chat history; the next turn generates from the
    appended generation prompt.
    """
    return tok.apply_chat_template(
        msgs_with_prior_assistant_and_feedback,
        tokenize=False, add_generation_prompt=True,
        enable_thinking=enable_thinking,
    )


# Global for _strip_thinking behavior. Set from --history_mode.
# 'strip' (default): drop the <think>...</think> block from a prior response
#                    before it is replayed as history.
# 'full'           : keep the full response unchanged.
_HISTORY_MODE = "strip"


def _strip_thinking(text: str, fallback_ans: str = "") -> str:
    """Strip a Qwen3-style `<think>...</think>` prefix, keeping what follows.

    Falls back to just \\boxed{ans} when only a partial thinking marker is
    present, i.e. the model opened <think> and never closed it.
    """
    if "</think>" in text:
        return text.split("</think>", 1)[1].lstrip("\n")
    if "<think>" in text:
        return f"\\boxed{{{fallback_ans}}}" if fallback_ans else ""
    return text


def build_prompt(tok, question: str, *, enable_thinking: bool) -> str:
    msgs = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": question + _user_suffix()},
    ]
    return _apply_ct(tok, msgs, enable_thinking=enable_thinking)


def extract_answer(text: str) -> str:
    """Extract the last \\boxed{...} content as the answer.

    For LCB (code) evals, dispatches to extract_code (last ```python``` fence)."""
    if _EVAL_NAME and _EVAL_NAME.startswith("livecodebench"):
        from lcb_verify import extract_code
        return extract_code(text)
    if _EVAL_NAME == "ifbench_test":
        # IFBench: the full response IS the answer (constraints are checked
        # against the raw text, not an extracted substring).
        return text
    # Strip thinking blocks first: a model may emit a speculative \boxed{}
    # inside <think>...</think> and nothing after it, in which case rfind
    # would grade the retracted answer.
    search_text = text
    # Qwen3-style <think>...</think>
    while True:
        ts = search_text.find("<think>")
        te = search_text.find("</think>")
        if ts < 0 or te < 0 or te < ts:
            break
        search_text = search_text[:ts] + search_text[te + len("</think>"):]
    i = search_text.rfind("\\boxed{")
    if i < 0:
        return ""
    depth = 0
    j = i + len("\\boxed{")
    start = j
    while j < len(search_text):
        c = search_text[j]
        if c == "{":
            depth += 1
        elif c == "}":
            if depth == 0:
                if _EXTRACT_SET_ANSWERS:
                    joined = _join_trailing_boxes(search_text, i, start, j)
                    if joined is not None:
                        return joined
                return search_text[start:j]
            depth -= 1
        j += 1
    return search_text[start:]


# --- set-valued ("find all X") answers split across several \boxed{} ------
#
# extract_answer takes the LAST \boxed{}, which is wrong when a model emits
# one box per element of a set answer. Joining them is opt-in: it changes grading.
_EXTRACT_SET_ANSWERS = False

_BOX_GLUE_CTRL = re.compile(r"\\[a-zA-Z]+")
_BOX_GLUE_WORD = re.compile(r"\b(?:and|or)\b")
_BOX_GLUE_SAFE = re.compile(r"^[\s,;\.\$\(\)\[\]\{\}\\&*\-•]*$")
_MAX_JOINED_BOXES = 6
_MAX_BOX_GLUE_CHARS = 25


def _join_trailing_boxes(search_text: str, last_open: int, last_start: int,
                         last_end: int) -> str | None:
    """If the final \boxed{} is the tail of a run of boxes separated only by
    punctuation / spacing / LaTeX control words / 'and'|'or', return the run
    joined with ", ". Otherwise None (caller keeps the last-box behaviour).

    Conservative: bounded run length, bounded glue length, and a bail-out if two
    boxes have identical content -- a repeat is restatement, not enumeration.
    """
    boxes = []
    i = 0
    while True:
        i = search_text.find("\\boxed{", i)
        if i < 0 or i > last_open:
            break
        j = i + len("\\boxed{")
        depth, start = 0, j
        while j < len(search_text):
            c = search_text[j]
            if c == "{":
                depth += 1
            elif c == "}":
                if depth == 0:
                    break
                depth -= 1
            j += 1
        boxes.append((start, j, i, min(j + 1, len(search_text))))
        i = start if j >= len(search_text) else j + 1
    if len(boxes) < 2 or boxes[-1][2] != last_open:
        return None
    run = [boxes[-1]]
    for k in range(len(boxes) - 2, -1, -1):
        gap = search_text[boxes[k][3]:run[0][2]]
        if len(gap) > _MAX_BOX_GLUE_CHARS:
            break
        g = _BOX_GLUE_WORD.sub(" ", _BOX_GLUE_CTRL.sub(" ", gap))
        if not _BOX_GLUE_SAFE.match(g):
            break
        run.insert(0, boxes[k])
        if len(run) >= _MAX_JOINED_BOXES:
            break
    if len(run) < 2:
        return None
    parts = [search_text[a:b].strip() for a, b, _, _ in run]
    if len(set(parts)) != len(parts):
        return None
    return ", ".join(parts)


def run_pass(llm, sp_factory, problems, prompts, k, pool: VerifyPool):
    """Generate n=k per prompt in one vllm call. Returns list of records."""
    from vllm import SamplingParams
    sp: SamplingParams = sp_factory(n=k)
    t0 = time.time()
    outs = _gen(llm, prompts, sp)
    gen_time = time.time() - t0
    # Flatten for verification
    flat_jobs: list[tuple[int, int, str, str]] = []  # (pidx, turn, gold, pred)
    for pidx, out in enumerate(outs):
        gold = problems[pidx]["gold"]
        for k_idx, comp in enumerate(out.outputs):
            ans = extract_answer(comp.text)
            flat_jobs.append((pidx, k_idx, gold, ans))
    results = pool.verify_many([(g, a) for _, _, g, a in flat_jobs])
    records = []
    for (pidx, turn, gold, ans), v in zip(flat_jobs, results):
        comp = outs[pidx].outputs[turn]
        records.append({
            "problem_idx": problems[pidx]["idx"],
            "turn": turn,
            "prompt": prompts[pidx],
            "response": comp.text,
            "extracted": ans,
            "gold": gold,
            "correct": (v is True),
            "verify_status": "ok" if v is not None else "timeout_or_err",
            "n_completion_tokens": len(comp.token_ids),
        })
    return records, gen_time


# --- how a prior wrong answer is rendered inside the feedback -------------
#
# repr() wraps a LaTeX answer in quotes before the model sees it, and doubles
# any backslash. That changes generation, not just display, so it is kept
# exactly as the published runs had it.


def _wrong_store(ans: str) -> str:
    """The form a wrong answer is accumulated in as histories[i]['prior_wrongs']."""
    return repr(ans)


def _wrong_restore(w: str) -> str:
    """Inverse of _wrong_store: recover the plain answer string."""
    if not w:
        return ""
    import ast
    try:
        return ast.literal_eval(w)
    except Exception:
        return w


def _ans_disp(ans: str) -> str:
    """How a wrong answer is SHOWN to the model inside a feedback sentence."""
    return repr(ans) if ans else "(no boxed answer)"


def _wrongs_disp(prior_wrongs: list[str]) -> str:
    """How the accumulated wrong-answer LIST is rendered inside the feedback.

    The entries are already repr()'d by _wrong_store.
    """
    return ", ".join(prior_wrongs)


def _feedback_text(ans: str, prior_wrongs: list[str],
                  code_metadata: dict = None) -> str:
    """Build the user turn text shown after a wrong answer.

    For LCB evals, wording branches on _CODE_FEEDBACK_MODE:
      - "generic": short "your code is wrong" feedback (matches math-baseline shape)
      - "execution": LCB-style detailed feedback using code_metadata
    """
    if _EVAL_NAME and _EVAL_NAME.startswith("livecodebench"):
        from lcb_verify import format_execution_feedback, format_generic_feedback
        if _CODE_FEEDBACK_MODE == "execution" and code_metadata:
            return format_execution_feedback(code_metadata)
        return format_generic_feedback()
    if _EVAL_NAME == "ifbench_test":
        from ifbench_verify import format_which_failed_feedback, format_ifbench_generic_feedback
        if _IF_FEEDBACK_MODE == "which_failed" and code_metadata:
            return format_which_failed_feedback(code_metadata)
        return format_ifbench_generic_feedback()
    ans_disp = _ans_disp(ans)
    return (
        f"Your previous answer of {ans_disp} is incorrect. "
        "Please try again, reasoning step by step, and put your final answer in \\boxed{}."
    )
def _build_random_k_msgs(question, pid, traces, wrongs, *, seed, turn, K):
    """Build the random-K sampled-failed-history message list.

    Shared by run_flex's failure_stream branch and run_revision's random_k mode,
    so rev@k is exactly the failure_stream branch generated without contrast and
    is directly comparable to FLEx@k.

    Samples K past failed traces, reproducible per (seed, pid, turn), with
    right-aligned feedback messages. K<=0 or no traces -> bare [system, user] (== pass@1).
    """
    import ast, random
    K = int(K)
    if K <= 0 or not traces:
        return [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": question + _user_suffix()},
        ]
    n_missing = len(traces) - len(wrongs)  # empty-extract count
    if len(traces) <= K:
        idxs = list(range(len(traces)))
    else:
        # random.Random doesn't accept tuples; hash into a stable int.
        seed_val = int(seed) * 1_000_003 + int(pid) * 101 + int(turn)
        rng = random.Random(seed_val)
        idxs = sorted(rng.sample(range(len(traces)), K))
    kept_traces = [traces[j] for j in idxs]
    # Right-align wrongs to traces (assume empties were earliest).
    kept_wrongs = []
    for j in idxs:
        w_idx = j - n_missing
        kept_wrongs.append(wrongs[w_idx] if 0 <= w_idx < len(wrongs) else "")
    msgs = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": question + _user_suffix()},
    ]
    for j_iter, (tr, w) in enumerate(zip(kept_traces, kept_wrongs)):
        w_ans = _wrong_restore(w)
        wrongs_so_far = [ww for ww in kept_wrongs[:j_iter + 1] if ww]
        v_text = _feedback_text(w_ans, wrongs_so_far)
        msgs.append({"role": "assistant", "content": _nonempty(tr)})
        msgs.append({"role": "user", "content": v_text})
    return msgs



def run_revision(llm, tok, sp_factory, problems, k, pool: VerifyPool,
                 enable_thinking: bool, base_temp: float = 0.7,
                 revision_history_mode: str = "accumulate", revision_history_k: int = 1,
                 seed: int = 42):
    """Sequential revision. Per-problem, stop on first correct (record remaining as skipped)."""
    from vllm import SamplingParams

    # Per-problem state: chat history (messages), done flag, list of prior wrong extractions.
    histories = []
    for p in problems:
        msgs = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": p["question"] + _user_suffix()},
        ]
        histories.append({"msgs": msgs, "done": False, "last_extracted": "",
                          "prior_wrongs": [], "failed_traces": []})

    all_records = []
    total_gen_time = 0.0
    for turn in range(k):
        active_idx = [i for i, h in enumerate(histories) if not h["done"]]
        if not active_idx:
            break

        sp_turn = sp_factory(n=1)

        if revision_history_mode == "random_k" and turn > 0:
            # rev@k with bounded context: rebuild the prompt each turn from a random-K
            # sample of prior FAILED traces (built identically to FLEx's failure_stream
            # branch, so rev@k == failure_stream branch without contrast).
            prompts = []
            for i in active_idx:
                rk_msgs = _build_random_k_msgs(
                    problems[i]["question"], problems[i]["idx"],
                    histories[i]["failed_traces"], histories[i]["prior_wrongs"],
                    seed=seed, turn=turn, K=revision_history_k,
                )
                prompts.append(tok.apply_chat_template(
                    rk_msgs, tokenize=False, add_generation_prompt=True,
                    enable_thinking=enable_thinking))
        else:
            # Turn 0: standard render. Turn > 0: route through the
            # multi-turn history renderer.
            def _mk(hist):
                m = hist["msgs"]
                if turn == 0 or len(m) < 3:
                    return tok.apply_chat_template(
                        m, tokenize=False, add_generation_prompt=True,
                        enable_thinking=enable_thinking,
                    )
                return _render_history_for_next_turn(tok, m,
                                                     enable_thinking=enable_thinking)
            prompts = [_mk(histories[i]) for i in active_idx]

        t0 = time.time()
        outs = _gen(llm, prompts, sp_turn)
        total_gen_time += time.time() - t0

        # Verify
        flat = []
        for j, i in enumerate(active_idx):
            comp = outs[j].outputs[0]
            ans = extract_answer(comp.text)
            flat.append((i, comp, ans, problems[i]["gold"]))
        results = pool.verify_many([(g, a) for _, _, a, g in flat])
        code_meta = getattr(pool, "last_metadata", None) or [{}] * len(flat)
        for (i, comp, ans, gold), v, md in zip(flat, results, code_meta):
            is_correct = v is True

            # Strip <think> before replaying the turn as history, otherwise the
            # accumulated context overflows on long chains.
            history_content = _history_content(comp.text, ans)
            histories[i]["msgs"].append({"role": "assistant", "content": history_content})

            histories[i]["last_extracted"] = ans
            if not is_correct and ans:
                histories[i]["prior_wrongs"].append(_wrong_store(ans))
            # rev@k random_k: track failed traces (matches FLEx) to sample from.
            if revision_history_mode == "random_k" and not is_correct:
                histories[i]["failed_traces"].append(history_content)

            all_records.append({
                "problem_idx": problems[i]["idx"],
                "turn": turn,
                "prompt": prompts[active_idx.index(i)],
                "response": comp.text,
                "extracted": ans,
                "gold": gold,
                "correct": is_correct,
                "verify_status": "ok" if v is not None else "timeout_or_err",
                "n_completion_tokens": len(comp.token_ids),
                "variant": "baseline",
            })

            if is_correct:
                histories[i]["done"] = True
            # Append the next-turn user prompt. Verifier-based (default): only after a
            # every turn regardless of correctness, since we can't know it's right.
            if not is_correct:
                feedback = _feedback_text(ans, histories[i]["prior_wrongs"], code_metadata=md)
                histories[i]["msgs"].append({"role": "user", "content": feedback})
    return all_records, total_gen_time
_COMPILE_USER_PROMPT = (
    "Summarize the attempted solution above without evaluating or correcting it. "
    "Return JSON only, no prose, no markdown fences:\n"
    "{\n"
    '  "final_answer": "...",\n'
    '  "approach": "one short phrase describing the main method",\n'
    '  "key_commitments": [\n'
    '    "up to three central assumptions, equations, or case splits copied from the attempt"\n'
    "  ]\n"
    "}\n"
    "Do not explain why the solution failed. Do not propose a new solution."
)
def _render_ids(tok, msgs, enable_thinking: bool) -> list[int]:
    """Render a chat-templated prompt and return its token ids (with generation
    prompt added). Qwen3 tokenizer returns a BatchEncoding dict when
    tokenize=True, so we render text first then encode.

    """
    # Render-time invariant: a blank assistant turn does not degrade output, it
    # kills the run -- the Mistral template raises jinja2 TemplateError on empty
    # content. The builders above already guarantee non-empty, but enforcing it at
    # this single choke point means a future builder cannot reintroduce the crash.
    if any(m.get("role") == "assistant" and not (m.get("content") or "").strip() for m in msgs):
        msgs = [dict(m, content=" ") if (m.get("role") == "assistant"
                                         and not (m.get("content") or "").strip()) else m
                for m in msgs]
    text = tok.apply_chat_template(
        msgs, tokenize=False, add_generation_prompt=True,
        enable_thinking=enable_thinking,
    )
    return tok.encode(text, add_special_tokens=False)


def run_flex(llm, tok, sp_factory, problems, k, pool: VerifyPool,
                           enable_thinking: bool, base_temp: float, flex_cfg):
    """Multi-turn revision with token-level contrastive decoding (in-engine).

    Each turn submits two paired requests per active problem to a single
    llm.generate call -- clean = [system, problem], failure_stream = [system,
    problem, wrongs..., feedback messages...]. FlexLogitsProcessor pairs the rows via
    SamplingParams.extra_args and overwrites both with a one-hot at the
    contrastively-sampled token, keeping the two KV caches in lockstep.

    Turn 0 is ordinary sampling (== pass@1 turn 0); turns > 0 apply FLEx. Same
    multi-turn and early-stopping bookkeeping as run_revision.
    """
    from flex_logits_processor import (
        EA_ROLE, EA_PAIR, EA_LAM, EA_ALPHA, EA_TEMP,
        EA_TOP_P, EA_TOP_K, EA_MIN_P, EA_DIRECTION, EA_SEED,
        ROLE_CLEAN, ROLE_FAILURE,
    )

    histories = []
    for p in problems:
        clean_msgs = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": p["question"] + _user_suffix()},
        ]
        # The failure-filled context starts as a copy of the clean one and
        # accumulates each failed attempt and its feedback as turns progress.
        failure_msgs = list(clean_msgs)
        histories.append({
            "clean_msgs": clean_msgs,
            "failure_msgs": failure_msgs,
            "done": False,
            "last_extracted": "",
            "prior_wrongs": [],
            # Raw failed traces, used by the last_k / random_k history modes.
            # so we can rebuild failure_msgs from scratch each turn as a single
            # user turn listing "Approach 1: ..., Approach 2: ...".
            "failed_traces": [],
            "last_trace": "",
            "last_ans": "",
        })

    all_records = []
    total_gen_time = 0.0

    for turn in range(k):
        active_idx = [i for i, h in enumerate(histories) if not h["done"]]
        if not active_idx:
            break

        if turn == 0:
            # Baseline pass@1 — no FLEx on first attempt
            prompts = [
                build_prompt(tok, problems[i]["question"], enable_thinking=enable_thinking)
                for i in active_idx
            ]
            sp = sp_factory(n=1)
            t0 = time.time()
            outs = _gen(llm, prompts, sp)
            total_gen_time += time.time() - t0
            for j, i in enumerate(active_idx):
                comp = outs[j].outputs[0]
                ans = extract_answer(comp.text)
                gold = problems[i]["gold"]
                results = pool.verify_many([(gold, ans)])
                v = results[0]
                md_here = (getattr(pool, "last_metadata", None) or [{}])[0]
                is_correct = v is True
                history_content = _strip_thinking(comp.text, fallback_ans=ans)
                histories[i]["failure_msgs"].append({"role": "assistant", "content": history_content})
                histories[i]["last_extracted"] = ans
                if not is_correct and ans:
                    histories[i]["prior_wrongs"].append(_wrong_store(ans))
                if not is_correct:
                    # Verifier-free: track ALL prior traces (can't label which failed).
                    histories[i]["failed_traces"].append(history_content)
                all_records.append({
                    "problem_idx": problems[i]["idx"],
                    "turn": 0,
                    "prompt": prompts[j],
                    "response": comp.text,
                    "extracted": ans,
                    "gold": gold,
                    "correct": is_correct,
                    "verify_status": "ok" if v is not None else "timeout_or_err",
                    "n_completion_tokens": len(comp.token_ids),
                    "variant": "flex",
                })
                if is_correct:
                    histories[i]["done"] = True
                # Append the failure_stream verbal feedback: wrong turns always; verifier-free
                if not is_correct:
                    feedback = _feedback_text(ans, histories[i]["prior_wrongs"],
                                            code_metadata=md_here)
                    histories[i]["failure_msgs"].append({"role": "user", "content": feedback})
            continue

        # ----- Revision turn t > 0: contrastive decoding (in-engine) -----
        # Build paired prompts: 2 per active problem.
        from vllm import SamplingParams
        from vllm.inputs import TokensPrompt
        prompts = []
        sp_pairs = []
        for i in active_idx:
            pid = problems[i]["idx"]
            if flex_cfg.history_mode == "last_k":
                # last_k: keep the K most recent failed traces + feedback messages.
                # K=0 -> [system, problem] only (control: no failure info).
                # K=N -> interleave [assistant=trace_i, user=feedback_i].
                import ast
                K = int(getattr(flex_cfg, "history_k", 1))
                traces = histories[i]["failed_traces"]
                wrongs = histories[i]["prior_wrongs"]
                # `traces` and `wrongs` are not index-aligned: every failed turn appends a
                # trace, but only one with an extractable answer appends a wrong. Traces are
                # matched to feedback messages by chronological offset; an unmatched trace gets an
                # empty feedback, never a neighbour's.
                if K <= 0 or not traces:
                    msgs = [
                        {"role": "system", "content": SYSTEM_PROMPT},
                        {"role": "user", "content": problems[i]["question"] + _user_suffix()},
                    ]
                else:
                    keep_from = max(0, len(traces) - K)
                    kept_traces = traces[keep_from:]
                    # For each kept trace, look up its aligned wrong. If wrongs is
                    # shorter than traces (empties dropped), the last len(wrongs) traces
                    # are the ones with wrongs. Assume traces without wrongs get "".
                    n_missing = len(traces) - len(wrongs)  # count of empty-extract traces
                    # Right-align wrongs to traces, i.e. assume the unmatched traces were the
                    # earliest ones.
                    kept_wrongs = []
                    for i_kept, _ in enumerate(kept_traces):
                        global_idx = keep_from + i_kept
                        w_idx = global_idx - n_missing
                        kept_wrongs.append(wrongs[w_idx] if 0 <= w_idx < len(wrongs) else "")
                    msgs = [
                        {"role": "system", "content": SYSTEM_PROMPT},
                        {"role": "user", "content": problems[i]["question"] + _user_suffix()},
                    ]
                    # feedback text at each step considers cumulative wrongs seen so far
                    for j, (tr, w) in enumerate(zip(kept_traces, kept_wrongs)):
                        w_ans = _wrong_restore(w)
                        wrongs_so_far = [ww for ww in kept_wrongs[:j+1] if ww]
                        v_text = _feedback_text(w_ans, wrongs_so_far)
                        msgs.append({"role": "assistant", "content": _nonempty(tr)})
                        msgs.append({"role": "user", "content": v_text})
                histories[i]["failure_msgs"] = msgs
            elif flex_cfg.history_mode == "random_k":
                # random_k: as last_k, but a random subset of the failed traces rather than
                # the most recent ones. Same right-aligned fallback.
                histories[i]["failure_msgs"] = _build_random_k_msgs(
                    problems[i]["question"], problems[i]["idx"],
                    histories[i]["failed_traces"], histories[i]["prior_wrongs"],
                    seed=flex_cfg.seed, turn=turn,
                    K=int(getattr(flex_cfg, "history_k", 1)),
                )
            cl_ids = _render_ids(tok, histories[i]["clean_msgs"], enable_thinking)
            fail_ids = _render_ids(tok, histories[i]["failure_msgs"], enable_thinking)
            # extra_args goes through ZMQ serialization so tuples become lists.
            # Use a string pair id to keep it hashable on the worker side.
            pair_id = f"p{pid}_t{turn}"

            sp_clean = SamplingParams(
                n=1,
                temperature=flex_cfg.temperature,   # passed through, sampler uses it but
                                                   # our one-hot logits dominate.
                max_tokens=flex_cfg.max_new_tokens,
                seed=flex_cfg.seed,
                extra_args={
                    EA_ROLE: ROLE_CLEAN,
                    EA_PAIR: pair_id,
                    EA_LAM: flex_cfg.lam_max,
                    EA_ALPHA: flex_cfg.alpha,
                    EA_TEMP: flex_cfg.temperature,
                    EA_TOP_P: flex_cfg.top_p,
                    EA_TOP_K: flex_cfg.top_k,
                    EA_MIN_P: flex_cfg.min_p,
                    EA_DIRECTION: flex_cfg.direction,
                    EA_SEED: flex_cfg.seed,
                },
            )
            sp_failure = SamplingParams(
                n=1,
                temperature=flex_cfg.temperature,
                max_tokens=flex_cfg.max_new_tokens,
                seed=flex_cfg.seed,
                extra_args={
                    EA_ROLE: ROLE_FAILURE,
                    EA_PAIR: pair_id,
                },
            )
            prompts.append(TokensPrompt(prompt_token_ids=cl_ids))
            sp_pairs.append(sp_clean)
            prompts.append(TokensPrompt(prompt_token_ids=fail_ids))
            sp_pairs.append(sp_failure)

        t0 = time.time()
        outs = _gen(llm, prompts, sp_pairs, use_tqdm=False)
        total_gen_time += time.time() - t0

        # outs is interleaved: [clean_0, anch_0, clean_1, anch_1, ...]. We use clean side.
        for j, i in enumerate(active_idx):
            cl_out = outs[2 * j].outputs[0]
            response_text = cl_out.text
            ans = extract_answer(response_text)
            gold = problems[i]["gold"]
            results = pool.verify_many([(gold, ans)])
            v = results[0]
            md_here = (getattr(pool, "last_metadata", None) or [{}])[0]
            is_correct = v is True

            history_content = _history_content(response_text, ans)
            histories[i]["failure_msgs"].append({"role": "assistant", "content": history_content})
            histories[i]["last_extracted"] = ans
            if not is_correct and ans:
                histories[i]["prior_wrongs"].append(_wrong_store(ans))
            if not is_correct:
                # Verifier-free: track ALL prior traces (can't label which failed).
                histories[i]["failed_traces"].append(history_content)
                histories[i]["last_trace"] = history_content
                histories[i]["last_ans"] = ans

            all_records.append({
                "problem_idx": problems[i]["idx"],
                "turn": turn,
                "prompt": "",   # large, skip
                "response": response_text,
                "extracted": ans,
                "gold": gold,
                "correct": is_correct,
                "verify_status": "ok" if v is not None else "timeout_or_err",
                "n_completion_tokens": len(cl_out.token_ids),
                "variant": "flex",
            })

            if is_correct:
                histories[i]["done"] = True
            if not is_correct:
                feedback = _feedback_text(ans, histories[i]["prior_wrongs"],
                                        code_metadata=md_here)
                histories[i]["failure_msgs"].append({"role": "user", "content": feedback})

    return all_records, total_gen_time


def aggregate(records, k, mode):
    """Compute pass@k-equivalent: per-problem, did ANY of the k turns succeed.

    is_critique=True records are LLM-judge calls from an older variant, not real
    attempts. They are filtered defensively: pass_at_k survives them (they are
    always False), but per_turn_pass_rate and first_success_turn do not.
    """
    records = [r for r in records if not r.get("is_critique")]
    by_p: dict[Any, list[bool]] = {}
    for r in records:
        by_p.setdefault(r["problem_idx"], []).append(r["correct"])
    per_problem = {pidx: any(corrs) for pidx, corrs in by_p.items()}
    n_p = len(per_problem)
    pass_at_k = sum(per_problem.values()) / max(1, n_p)
    # First-success turn per problem (None if never)
    first_success = {}
    for pidx, corrs in by_p.items():
        idx = next((j for j, c in enumerate(corrs) if c), None)
        first_success[pidx] = idx
    # Per-turn pass rate
    per_turn = {}
    for r in records:
        per_turn.setdefault(r["turn"], []).append(r["correct"])
    per_turn_rate = {t: sum(v)/len(v) for t, v in per_turn.items()}
    return {
        "mode": mode,
        "k": k,
        "n_problems": n_p,
        "pass_at_k": pass_at_k,
        "per_turn_pass_rate": per_turn_rate,
        "first_success_turn": first_success,
        "n_records": len(records),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="Path to HF model dir")
    ap.add_argument("--model_name", required=True, help="Short name for output dir")
    ap.add_argument("--eval", required=True,
                    choices=["aime25", "aime26", "hmmt26", "imo_answerbench",
                             "livecodebench_v6_1055", "ifbench_test",
                             "imobench2"],  # imobench2: deprecated alias for imo_answerbench
                    metavar="{aime25,aime26,hmmt26,imo_answerbench,livecodebench_v6_1055,ifbench_test}")
    ap.add_argument("--problem_shard", default="1/1",
                    help="'i/N' — keep only problems where idx%%N==i. Lets a single run run across "
                         "N GPUs in parallel (each covers disjoint 1/N of problems), merged post-hoc. "
                         "Default '1/1' = no sharding. Encoded in output dir as _shardIofN when N>1.")
    ap.add_argument("--temp", type=float, required=True)
    ap.add_argument("--mode", required=True, choices=["pass8", "rev8", "flex8"],
                    help="pass8 = k independent attempts; rev8 = sequential revision; "
                         "flex8 = FLEx (paired-context contrastive decoding)")
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--force", action="store_true",
                    help="Overwrite existing config.json in target dir even if knobs "
                         "differ. Use ONLY when you knowingly want to replace a run.")
    ap.add_argument("--top_p", type=float, default=1.0)
    ap.add_argument("--top_k", type=int, default=-1,
                    help="Top-K truncation; -1 = disabled. Qwen3 no-think recommended = 20.")
    ap.add_argument("--min_p", type=float, default=0.0,
                    help="Min-P sampling; 0 = disabled.")
    ap.add_argument("--repetition_penalty", type=float, default=1.0,
                    help="Repetition penalty (1.0 = disabled). Some families require it "
                         "left at 1.0 for every published run. Rejected for --mode "
                         "flex8: see the note on inert sampling knobs in main().")
    ap.add_argument("--max_tokens", type=int, default=8192)
    ap.add_argument("--max_model_len", type=int, default=16384)
    ap.add_argument("--rope_scaling_factor", type=float, default=None,
                    help="Apply YaRN rope_scaling with this factor at engine init. "
                         "Qwen3 native context = 40960; factor=2.0 -> 81920. "
                         "Warning: static YaRN can degrade quality on shorter inputs; "
                         "only enable when accumulated context > 40960.")
    ap.add_argument("--tp", type=int, default=1)
    ap.add_argument("--gpu_mem_util", type=float, default=0.90)
    ap.add_argument("--enable_thinking", action="store_true", help="Default off = nothink mode for Qwen3")
    # Contrastive decoding (--mode flex8)
    # --- FLEx -----------------------------------------------------------------
    ap.add_argument("--flex_lambda", type=float, default=0.8,
                    help="lambda in (1+lambda)*clean - lambda*failure_filled")
    ap.add_argument("--flex_alpha", type=float, default=1e-3,
                    help="alpha-plausibility mask threshold (Li et al. 2023)")
    ap.add_argument("--flex_direction", default="forward", choices=["forward", "reverse"],
                    help="Which distribution to extrapolate away from. 'forward' promotes the "
                         "clean context (use when pass@k > rev@k, i.e. math and IF). 'reverse' "
                         "promotes the failure-filled context (use when rev@k > pass@k, i.e. "
                         "code with execution feedback).")
    ap.add_argument("--flex_history", default="accumulate",
                    choices=["accumulate", "last_k", "random_k"],
                    help="What the FAILURE-FILLED context carries. 'accumulate' (default): every "
                         "prior attempt and feedback. 'last_k'/'random_k': at most --flex_history_k "
                         "of them. Truncation is required past k=8 -- accumulate overflows the "
                         "context window -- and is also the axis of the K-ablation.")
    ap.add_argument("--flex_history_k", type=int, default=None,
                    help="K for --flex_history last_k/random_k. K=0 means problem only.")
    ap.add_argument("--force_flex_engine", action="store_true",
                    help="Run a pass8/rev8 baseline on the FLEx engine (paired scheduler + logits "
                         "processor). The two engines draw different samples, so a "
                         "default-engine baseline is not comparable with FLEx. Adds "
                         "_flexeng to the run name.")

    # --- rev@k baseline -------------------------------------------------------
    ap.add_argument("--rev_history", default="accumulate", choices=["accumulate", "random_k"],
                    help="Same truncation knob for the rev@k baseline's single context. Needed "
                         "from k=64 upward; at k<=16 the baseline still fits untruncated.")
    ap.add_argument("--rev_history_k", type=int, default=None,
                    help="K for --rev_history random_k.")


    ap.add_argument("--out_root", default=str(RESULTS_ROOT),
                    help="Where results are written. Defaults to $RESULTS_ROOT, "
                         "else <checkout>/results. Result roots run to several TB.")
    ap.add_argument("--legacy_double_bos", action="store_true",
                    help="Restore add_special_tokens=True for str prompts, the "
                         "pre-fix behaviour. Escape hatch for a family whose chat "
                         "template omits a BOS the tokenizer is expected to supply "
                         "-- see the BOS-duplication guard above _gen().")
    ap.add_argument("--enforce_eager", action="store_true")
    # Mistral-native loading (for models whose HF config isn't auto-resolvable, e.g.
    # Mistral-Small-4 "mistral4" -> MistralLarge3ForCausalLM with llama_4_scaling rope).
    # Defaults are "auto" -> no-op for every existing model.
    ap.add_argument("--config_format", default="auto")
    ap.add_argument("--load_format", default="auto")
    ap.add_argument("--tokenizer", default=None,
                    help="Override the tokenizer path for BOTH run_eval and the vLLM engine "
                         "(default: --model). Needed for Ministral-3-*-BF16, whose bundled "
                         "tokenizer_config.json uses the known-bad Mistral regex and strips every "
                         "leading space (see _tokenizer_drops_whitespace). Point this at the "
                         "sibling non-BF16 checkpoint dir, which ships the correct tokenizer.")
    ap.add_argument("--tokenizer_mode", default="auto")
    # Force vLLM's model implementation. "auto" picks the native class when one
    # exists, else the transformers backend; "transformers" forces the latter.
    ap.add_argument("--model_impl", default="auto")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    # Grading this eval runs model-generated Python as the invoking user. Say so
    # once, up front, rather than leaving it to the docs -- see verify_lcb_one.py.
    if args.eval.startswith("livecodebench"):
        print("[run_eval] WARNING: LiveCodeBench grading EXECUTES model-generated "
              "Python on this machine, as you, with your filesystem, credentials "
              "and network. The verifier caps memory and CPU but is NOT a sandbox. "
              "Run this inside a container or a throwaway VM.", flush=True)

    # FlexLogitsProcessor samples from the combined distribution itself, applying
    # temperature only, then forces the chosen token as a one-hot -- so vLLM's
    # own truncation and penalty knobs never see a contrasted step. Every
    # published run leaves all four at the defaults below, so this rejects
    # nothing that has been run; it exists so a sweep cannot silently compare a
    # baseline that honours them against a FLEx arm that does not.
    if args.mode == "flex8":
        _inert = [("--top_p", args.top_p, 1.0), ("--top_k", args.top_k, -1),
                  ("--min_p", args.min_p, 0.0),
                  ("--repetition_penalty", args.repetition_penalty, 1.0)]
        _bad = [f"{f}={v!r} (inert; must be {d!r})" for f, v, d in _inert if v != d]
        if _bad:
            ap.error("these sampling knobs are not applied on FLEx-contrasted "
                     "tokens, so setting them would silently differ from the "
                     "baselines: " + ", ".join(_bad))

    # Qwen3 revision runs need YaRN: native context is 40960 and an 8-turn chain
    # accumulates past it, dying partway through rather than refusing up front.
    # Factors mirror the per-domain table in scripts/launch/make_runs.py. YaRN
    # extends the window to native * factor, so max_model_len is raised to match
    # -- leaving it lower just moves the death further down the chain. Passing
    # either flag explicitly disables this; non-Qwen3 families are untouched.
    _QWEN3_YARN = {"aime25": 4.0, "aime26": 4.0, "hmmt26": 4.0,
                   "imo_answerbench": 4.0, "imobench2": 4.0,
                   "ifbench_test": 2.0, "livecodebench_v6_1055": 2.0}
    if args.mode in ("rev8", "flex8") and args.rope_scaling_factor is None:
        try:
            _hf_cfg = json.load(open(Path(args.model) / "config.json"))
        except Exception:
            _hf_cfg = {}                              # config unreadable; fall back to the path
        _mtype = _hf_cfg.get("model_type") or Path(args.model).name
        if _mtype.lower().startswith("qwen3"):
            args.rope_scaling_factor = _QWEN3_YARN.get(args.eval, 2.0)
            _native = int(_hf_cfg.get("max_position_embeddings", 40960))
            args.max_model_len = max(args.max_model_len,
                                     int(_native * args.rope_scaling_factor))
            print(f"[run_eval] Qwen3 + {args.mode}: defaulting to YaRN "
                  f"factor={args.rope_scaling_factor}, max_model_len={args.max_model_len}",
                  flush=True)

    global _HISTORY_MODE, _EVAL_NAME, _CODE_FEEDBACK_MODE, _IF_FEEDBACK_MODE
    _EVAL_NAME = args.eval
    # One feedback mode per eval; not user-selectable.
    _CODE_FEEDBACK_MODE = "execution"
    _IF_FEEDBACK_MODE = "which_failed"
    if _EVAL_NAME.startswith("livecodebench"):
        print(f"[run_eval] LCB eval; code_feedback_mode = {_CODE_FEEDBACK_MODE!r}", flush=True)
    if _EVAL_NAME == "ifbench_test":
        print(f"[run_eval] IFBench eval; if_feedback_mode = {_IF_FEEDBACK_MODE!r}", flush=True)

    # Canonical mode-dir name from naming.py -- do NOT hand-compute a directory
    # name anywhere else. When this drifted from the dispatcher's, new runs
    # silently overwrote older baselines under a shared default dir.
    import sys as _sys
    _scripts_dir = str(Path(__file__).resolve().parent)
    if _scripts_dir not in _sys.path:
        _sys.path.insert(0, _scripts_dir)
    from naming import mode_dir as _mode_dir, run_signature as _run_signature

    # --- BOS-duplication guard (see _gen / _bos_would_duplicate above) -------
    # Probe the tokenizer BEFORE naming, so an affected family gets the _bosfix
    # suffix and cannot overwrite a pre-fix result directory. Unaffected families
    # get no suffix, leaving published dir names unchanged.
    global _ADD_SPECIAL_TOKENS
    _ADD_SPECIAL_TOKENS = args.legacy_double_bos
    try:
        from transformers import AutoTokenizer as _AT
        _probe_tok = _AT.from_pretrained(args.model, trust_remote_code=True)
        _bos_dup = _bos_would_duplicate(_probe_tok)
        del _probe_tok
    except Exception as _e:
        print(f"[run_eval] WARNING: BOS-duplication probe failed ({_e!r}); "
              "assuming unaffected family.", flush=True)
        _bos_dup = False
    # --legacy_double_bos restores the pre-fix encoding, so the run must also
    # go back to the pre-fix directory name -- tagging it _bosfix would collide
    # with a genuinely fixed run at the same settings.
    _bos_fix_active = _bos_dup and not args.legacy_double_bos
    if _bos_fix_active:
        print("[run_eval] tokenizer duplicates BOS on str prompts; "
              "using the single-BOS encoding (dir gets _bosfix).", flush=True)
    elif _bos_dup:
        print("[run_eval] tokenizer duplicates BOS on str prompts, but "
              "--legacy_double_bos was passed; keeping the pre-fix encoding.",
              flush=True)

    mode_suffix = _mode_dir(
        args.mode,
        thinking=args.enable_thinking,
        flex_lambda=args.flex_lambda if args.mode == "flex8" else None,
        flex_alpha=args.flex_alpha if args.mode == "flex8" else None,
        flex_direction=args.flex_direction if args.mode == "flex8" else None,
        flex_history=args.flex_history if args.mode == "flex8" else None,
        flex_history_k=args.flex_history_k if (args.mode == "flex8"
                       and args.flex_history != "accumulate") else None,
        rev_history=args.rev_history if args.mode == "rev8" else None,
        rev_history_k=args.rev_history_k if (args.mode == "rev8"
                      and args.rev_history != "accumulate") else None,
        force_flex_engine=args.force_flex_engine,
        top_p=args.top_p, top_k=args.top_k, min_p=args.min_p,
        seed=args.seed,
        max_tokens=args.max_tokens,
        rope_scaling_factor=args.rope_scaling_factor,
        problem_shard=args.problem_shard,
    )
    out_dir = Path(args.out_root) / args.model_name / args.eval / f"temp{args.temp}" / mode_suffix
    out_dir.mkdir(parents=True, exist_ok=True)
    # Write-guard: refuse to run if an incompatible config.json already exists.
    # Catches naming-collision bugs BEFORE compute is wasted (would have caught
    # both the α-mask and topp/topk incidents).
    cfg_path = out_dir / "config.json"
    new_sig = _run_signature(
        model_name=args.model_name, eval_name=args.eval, temp=args.temp,
        mode=args.mode, k=args.k,
        thinking=args.enable_thinking,
        flex_lambda=args.flex_lambda if args.mode == "flex8" else None,
        flex_alpha=args.flex_alpha if args.mode == "flex8" else None,
        flex_direction=args.flex_direction if args.mode == "flex8" else None,
        flex_history=args.flex_history if args.mode == "flex8" else None,
        flex_history_k=args.flex_history_k if (args.mode == "flex8"
                       and args.flex_history != "accumulate") else None,
        rev_history=args.rev_history if args.mode == "rev8" else None,
        rev_history_k=args.rev_history_k if (args.mode == "rev8"
                      and args.rev_history != "accumulate") else None,
        force_flex_engine=args.force_flex_engine,
        top_p=args.top_p, top_k=args.top_k, min_p=args.min_p,
        seed=args.seed,
        max_tokens=args.max_tokens,
        rope_scaling_factor=args.rope_scaling_factor,
        problem_shard=args.problem_shard,
        max_model_len=args.max_model_len,
    )
    if cfg_path.exists():
        try:
            prev = json.load(open(cfg_path))
        except Exception:
            prev = None
        if prev is not None:
            # Compat: a config.json written by an older build may lack keys
            # added since. Treat a missing key as equal to its current default
            # rather than false-alarming on a field that did not exist then.
            _default_equiv = {
                "flex_direction": "forward",
                "flex_history": "accumulate",
                "rev_history": "accumulate",
                "force_flex_engine": False,
                "problem_shard": "1/1",
            }
            def _eq(a, b, key):
                if a == b: return True
                # If either side has the default and the other is missing/None, treat as equal
                d = _default_equiv.get(key)
                if d is not None and ((a is None and b == d) or (b is None and a == d)):
                    return True
                return False
            diffs = [k for k in new_sig if not _eq(new_sig.get(k), prev.get(k), k)]
            if diffs and not args.force:
                print(f"[run_eval][FATAL] {out_dir} already holds a run with "
                      f"different config; refusing to overwrite. Diffs: {diffs}.\n"
                      f"  prev: {json.dumps({k: prev.get(k) for k in diffs})}\n"
                      f"  new:  {json.dumps({k: new_sig.get(k) for k in diffs})}\n"
                      f"Pass --force to overwrite (data loss).", flush=True)
                sys.exit(2)
    with open(cfg_path, "w") as f:
        json.dump(new_sig, f, indent=2)

    # Loud banner: everything that governs the produced accuracies goes here,
    # so mis-dir'd runs are visible at a glance in the .out log.
    print(f"[run_eval] out -> {out_dir}", flush=True)
    print(f"[run_eval] config -> {json.dumps(new_sig)}", flush=True)

    problems = load_problems(args.eval)
    print(f"[run_eval] loaded {len(problems)} problems from {args.eval}", flush=True)
    # Problem-sharding (default "1/1" = no-op): split by problem index modulo N
    # into disjoint shards, each a separate run, concatenated post-hoc with
    # summary.json recomputed across them.
    if args.problem_shard != "1/1":
        shard_i, shard_n = args.problem_shard.split("/")
        shard_i, shard_n = int(shard_i), int(shard_n)
        assert 0 <= shard_i < shard_n, f"invalid shard {args.problem_shard}: need 0 <= i < N"
        problems = [p for k, p in enumerate(problems) if k % shard_n == shard_i]
        print(f"[run_eval] problem_shard={args.problem_shard} -> {len(problems)} problems in this shard", flush=True)

    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    # Some Mistral-format repos ship an HF tokenizer whose pre-tokenizer regex
    # deletes whitespace. vLLM loads tekken.json and is unaffected, but this HF
    # object renders the chat templates, so a bad one corrupts every turn but
    # the first.
    _tok_kw = {}
    tok = AutoTokenizer.from_pretrained(args.tokenizer or args.model, **_tok_kw)
    _ws = _tokenizer_drops_whitespace(tok)
    if _ws:
        print("[run_eval] *** WARNING: BROKEN TOKENIZER *** "
              f"{args.tokenizer or args.model}: {_ws}. This model is being fed "
              "whitespace-destroyed input and its numbers are not comparable with a "
              "correctly-tokenized run. Pass --tokenizer <dir with a good tokenizer_config.json>.",
              flush=True)


    print(f"[run_eval] loading vllm: {args.model} tp={args.tp}", flush=True)
    # FLEx: register the in-engine batch-level LogitsProcessor.
    extra_llm_kwargs = {}
    # Some text models register as ForConditionalGeneration and route through
    # the multimodal path anyway. Capping images at 0 tells vLLM not to reserve
    # KV/compute headroom for them. No-op for text-only models.
    extra_llm_kwargs["limit_mm_per_prompt"] = {"image": 0}
    # FLEx engine wiring. flex8 needs it by construction; a pass8/rev8 baseline
    # opts in with --force_flex_engine so its numbers sit on the same numerical
    # substrate (the two engines draw different samples).
    _use_flex_engine = (args.mode == "flex8") or args.force_flex_engine
    if _use_flex_engine:
        # Make scripts/core importable when vLLM resolves the FQCN below, in the
        # engine-core process and in every worker.
        import sys as _sys
        _scripts_dir = str(Path(__file__).resolve().parent)
        if _scripts_dir not in _sys.path:
            _sys.path.insert(0, _scripts_dir)

        from flex_logits_processor import FlexLogitsProcessor
        extra_llm_kwargs["logits_processors"] = [FlexLogitsProcessor]

        # Strict-gate paired scheduler: holds whichever half drifts ahead so the combine
        # only fires at matched decode positions. Required for correctness, not speed
        # -- see METHOD.md.
        extra_llm_kwargs["scheduler_cls"] = "flex_scheduler.FlexScheduler"
        # Sync scheduling: async batch-queue lag reintroduces the same offset the
        # gate exists to prevent.
        extra_llm_kwargs["async_scheduling"] = False
        print("[run_eval] FLEx engine: strict-gate paired scheduler (sync) "
              "+ contrastive logits processor", flush=True)

    # YaRN rope scaling, opt-in. Merged onto the model's existing rope block so
    # secondary keys survive, and mirrored to rope_parameters, which some
    # architectures read instead of rope_scaling.
    if args.rope_scaling_factor is not None:
        import json as _json
        from transformers import AutoConfig as _AutoConfig
        _model_cfg = _json.load(open(Path(args.model) / "config.json"))
        # Prefer the loaded transformers config as source of truth for the merged
        # rope block — it may have model-family-specific keys (rope_theta) that
        # aren't in the raw JSON's rope_scaling entry.
        try:
            _loaded = _AutoConfig.from_pretrained(args.model, trust_remote_code=True)
            _existing_rp = dict(getattr(_loaded, "rope_parameters", None) or {})
        except Exception:
            _existing_rp = {}
        # Fallback: raw JSON rope_scaling, which not every architecture provides.
        if not _existing_rp:
            _existing_rp = dict(_model_cfg.get("rope_scaling") or {})
        # Ensure rope_theta is populated (top-level in raw JSON for some models).
        _existing_rp.setdefault("rope_theta", _model_cfg.get("rope_theta", 10000))
        _existing_rp["rope_type"] = "yarn"
        _existing_rp["factor"] = args.rope_scaling_factor
        _existing_rp.setdefault(
            "original_max_position_embeddings",
            _model_cfg.get("max_position_embeddings", 40960),
        )
        # Set both rope_scaling AND rope_parameters — Qwen3 reads rope_scaling,
        # Some families read rope_parameters rather than rope_scaling.
        extra_llm_kwargs["hf_overrides"] = {
            "rope_scaling": dict(_existing_rp),
            "rope_parameters": dict(_existing_rp),
        }
        print(f"[run_eval] YaRN rope_scaling factor={args.rope_scaling_factor} "
              f"orig_max_pos={_existing_rp['original_max_position_embeddings']} "
              f"merged_keys={list(_existing_rp.keys())} "
              f"(effective max ~ {int(_existing_rp['original_max_position_embeddings'] * args.rope_scaling_factor)})", flush=True)

    # Mistral-native loading path, passed through only when non-"auto" so every
    # other model's loading is byte-for-byte unchanged: config_format and
    # load_format=mistral select the consolidated weights and their name remap.
    if args.config_format != "auto":
        extra_llm_kwargs["config_format"] = args.config_format
    if args.load_format != "auto":
        extra_llm_kwargs["load_format"] = args.load_format
    if args.tokenizer_mode != "auto":
        extra_llm_kwargs["tokenizer_mode"] = args.tokenizer_mode
    if getattr(args, "model_impl", "auto") != "auto":
        extra_llm_kwargs["model_impl"] = args.model_impl
        print(f"[run_eval] model_impl={args.model_impl} (forced backend ablation)", flush=True)
    if args.config_format == "mistral":
        # Mistral-Small-4 uses DeepSeek-style MLA attention; the MLA flash backend is
        # what the offline load test used successfully on A100. Set before engine init.
        os.environ.setdefault("VLLM_ATTENTION_BACKEND", "FLASH_ATTN_MLA")
        print("[run_eval] VLLM_ATTENTION_BACKEND=FLASH_ATTN_MLA (mistral-native)", flush=True)

    if args.tokenizer:
        extra_llm_kwargs["tokenizer"] = args.tokenizer
    llm = LLM(
        model=args.model,
        tensor_parallel_size=args.tp,
        dtype="auto",
        trust_remote_code=True,
        gpu_memory_utilization=args.gpu_mem_util,
        max_model_len=args.max_model_len,
        enforce_eager=args.enforce_eager,
        seed=args.seed,
        disable_custom_all_reduce=True,
        **extra_llm_kwargs,
    )

    def sp_factory(n: int, temp_override: float = None):
        return SamplingParams(
            n=n,
            temperature=args.temp if temp_override is None else temp_override,
            top_p=args.top_p,
            top_k=args.top_k,
            min_p=args.min_p,
            repetition_penalty=args.repetition_penalty,
            max_tokens=args.max_tokens,
            seed=args.seed,
        )

    if _EVAL_NAME and _EVAL_NAME.startswith("livecodebench"):
        from verify_pool_lcb import CodeVerifyPool
        pool = CodeVerifyPool(n_workers=16, per_test_timeout=6, subproc_wall_timeout=180)
    elif _EVAL_NAME == "ifbench_test":
        from verify_pool_ifbench import IFVerifyPool
        pool = IFVerifyPool(n_workers=8)
    else:
        pool = VerifyPool(n_workers=8, per_call_timeout=10.0, wrap_pred=True)
    t_start = time.time()
    try:
        if args.mode == "pass8":
            prompts = [build_prompt(tok, p["question"], enable_thinking=args.enable_thinking) for p in problems]
            records, gen_time = run_pass(llm, sp_factory, problems, prompts, args.k, pool)
        elif args.mode == "flex8":
            from flex_config import FlexConfig
            flex_cfg = FlexConfig(
                lam_max=args.flex_lambda,
                alpha=args.flex_alpha,
                max_new_tokens=args.max_tokens,
                temperature=args.temp,
                seed=args.seed,
                top_p=args.top_p,
                top_k=args.top_k,
                min_p=args.min_p,
                direction=args.flex_direction,
                history_mode=args.flex_history,
                history_k=args.flex_history_k,
            )
            print(f"[run_eval] FLEx cfg: {flex_cfg}", flush=True)
            records, gen_time = run_flex(
                llm, tok, sp_factory, problems, args.k, pool,
                enable_thinking=args.enable_thinking, base_temp=args.temp,
                flex_cfg=flex_cfg)
        else:
            records, gen_time = run_revision(
                llm, tok, sp_factory, problems, args.k, pool,
                enable_thinking=args.enable_thinking,
                base_temp=args.temp,
                revision_history_mode=args.rev_history,
                revision_history_k=args.rev_history_k,
                seed=args.seed)
    finally:
        pool.close()
    wall = time.time() - t_start

    raw_path = out_dir / "raw.jsonl"
    # LCB gold blobs can be 30 MB each; embedded in every record they cause ~30 GB
    # peak RSS during json.dumps serialization. For LCB, strip gold from raw records
    # (deterministic per problem_idx; can be rejoined from the data JSONL if needed).
    strip_gold = args.eval.startswith("livecodebench") or args.eval == "ifbench_test"
    with open(raw_path, "w") as f:
        for r in records:
            if strip_gold and "gold" in r:
                r = {k: v for k, v in r.items() if k != "gold"}
            f.write(json.dumps(r) + "\n")

    summary = aggregate(records, args.k, args.mode)
    summary["wall_time_s"] = wall
    summary["gen_time_s"] = gen_time
    summary["model"] = args.model_name
    summary["model_path"] = args.model
    summary["eval"] = args.eval
    summary["temp"] = args.temp
    summary["enable_thinking"] = args.enable_thinking
    with open(out_dir / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    print(f"[run_eval] DONE  pass@{args.k}={summary['pass_at_k']:.3f}  "
          f"wall={wall:.1f}s gen={gen_time:.1f}s  records={len(records)}", flush=True)


if __name__ == "__main__":
    main()
