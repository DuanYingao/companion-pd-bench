"""Workload builders.

Every builder returns ``list[Session]``; a Session is a list of ``ReqSpec`` that are sent
sequentially (multi-turn), while different sessions run concurrently.

Prompts are token-id lists built with the model's chat template, so the exact token sequence
(and therefore prefix-cache behaviour and PD KV hand-off) is controlled by the benchmark.
"""
from __future__ import annotations

import random
from dataclasses import dataclass, field

from . import data


@dataclass
class ReqSpec:
    prompt_ids: list[int]
    max_tokens: int
    group: str = "fg"
    meta: dict = field(default_factory=dict)


Session = list[ReqSpec]


def _fits(ids: list[int], max_tokens: int, ctx_limit: int | None) -> bool:
    return ctx_limit is None or len(ids) + max_tokens <= ctx_limit


def _chat_overhead(tok) -> int:
    return len(tok.render_chat([{"role": "system", "content": "x"}, {"role": "user", "content": "x"}])) - 2


def _take(sessions: list[Session], n_requests: int) -> list[Session]:
    out, total = [], 0
    for s in sessions:
        if total >= n_requests:
            break
        out.append(s)
        total += len(s)
    return out


# --------------------------------------------------------------------------- fixed
def fixed(tok, n_requests, max_tokens, seed, ctx_limit=None, group="fg", input_tokens=256, **_):
    """Unique random prompt of ~input_tokens tokens per request (no shared prefix)."""
    rng = random.Random(seed)
    body = max(8, input_tokens - _chat_overhead(tok) - 4)
    sessions = []
    for i in range(n_requests):
        text = data.user_message(tok, rng, body)
        ids = tok.render_chat([{"role": "system", "content": "You are a helpful companion."},
                               {"role": "user", "content": text}])
        if _fits(ids, max_tokens, ctx_limit):
            sessions.append([ReqSpec(ids, max_tokens, group, {"workload": "fixed"})])
    return sessions


# --------------------------------------------------------------------------- roleplay
def roleplay(tok, n_requests, max_tokens, seed, ctx_limit=None, group="fg",
             persona_tokens=512, persona_mode="fixed", n_characters=4, user_tokens=48, **_):
    """persona_mode: random (new character every request) | fixed (one character) | multi (N characters)."""
    rng = random.Random(seed)
    chars = []
    if persona_mode == "fixed":
        chars = [data.make_character(tok, persona_tokens, rng)]
    elif persona_mode == "multi":
        chars = [data.make_character(tok, persona_tokens, rng) for _ in range(n_characters)]
    sessions = []
    for i in range(n_requests):
        name, persona = chars[rng.randrange(len(chars))] if chars else data.make_character(tok, persona_tokens, rng)
        q = data.user_message(tok, rng, user_tokens)
        ids = tok.render_chat([{"role": "system", "content": persona}, {"role": "user", "content": q}])
        if _fits(ids, max_tokens, ctx_limit):
            sessions.append([ReqSpec(ids, max_tokens, group, {"workload": "roleplay", "character": name})])
    return sessions


# --------------------------------------------------------------------------- multiturn
def multiturn(tok, n_requests, max_tokens, seed, ctx_limit=None, group="fg",
              turns=10, strategy="full", recent_k=3, persona_tokens=128, user_tokens=40,
              assistant_tokens=130, summary_tokens=150, summarize_every=4, **_):
    """Growing conversation. strategy: full | recent | summary.

    Assistant turns are synthetic (pre-generated) so every request is deterministic and
    prefixes between consecutive turns are identical -> prefix cache can help.
    The `summary` strategy refreshes a summary every `summarize_every` turns and issues an
    extra request (group='summarize') whose cost is reported separately.
    """
    rng = random.Random(seed)
    sessions: list[Session] = []
    total = 0
    while total < n_requests:
        name, persona = data.make_character(tok, persona_tokens, rng)
        us = [data.user_message(tok, rng, user_tokens) for _ in range(turns)]
        asst = [data.assistant_message(tok, rng, assistant_tokens, name) for _ in range(turns)]
        summary_text = ""
        summarized_upto = 0
        sess: Session = []
        for t in range(1, turns + 1):
            sys_content = persona
            first_turn = 0
            if strategy == "recent":
                first_turn = max(0, t - 1 - recent_k)
            elif strategy == "summary":
                boundary = ((t - 1) // summarize_every) * summarize_every
                if boundary > summarized_upto:
                    hist = []
                    for j in range(boundary):
                        hist += [{"role": "user", "content": us[j]}, {"role": "assistant", "content": asst[j]}]
                    hist.append({"role": "user", "content": f"Summarize our conversation so far in about {summary_tokens} tokens."})
                    sum_ids = tok.render_chat([{"role": "system", "content": persona}] + hist)
                    if _fits(sum_ids, summary_tokens, ctx_limit):
                        sess.append(ReqSpec(sum_ids, summary_tokens, "summarize",
                                            {"workload": "multiturn", "turn": t, "kind": "summarize"}))
                    summary_text = data.fit_text(tok, summary_tokens, lambda: data.story_sentence(rng, "The user"),
                                                 prefix="Summary of the conversation so far:")
                    summarized_upto = boundary
                if summarized_upto:
                    sys_content = persona + "\n\n" + summary_text
                first_turn = summarized_upto
            msgs = [{"role": "system", "content": sys_content}]
            for j in range(first_turn, t - 1):
                msgs += [{"role": "user", "content": us[j]}, {"role": "assistant", "content": asst[j]}]
            msgs.append({"role": "user", "content": us[t - 1]})
            ids = tok.render_chat(msgs)
            if _fits(ids, max_tokens, ctx_limit):
                sess.append(ReqSpec(ids, max_tokens, group, {"workload": "multiturn", "turn": t, "strategy": strategy}))
        sessions.append(sess)
        total += sum(1 for r in sess if r.group == group)
    return sessions


# --------------------------------------------------------------------------- memory
def memory(tok, n_requests, max_tokens, seed, ctx_limit=None, group="fg",
           memory_tokens=512, order="char_first", change_prob=0.0, n_users=16,
           persona_tokens=256, history_tokens=256, user_tokens=40, **_):
    """Character + user memory + history + question.

    order: char_first  -> [persona][memory][history][question]  (persona shared across users)
           memory_first-> [memory][persona][history][question]
    change_prob: probability that a user's memory is edited (one random item replaced) before a request.
    """
    rng = random.Random(seed)
    name, persona = data.make_character(tok, persona_tokens, rng)
    users = []
    for _ in range(n_users):
        items = data.make_memory_items(rng, memory_tokens, tok) if memory_tokens > 0 else []
        half = max(8, history_tokens // 4)
        hist = [{"role": "user", "content": data.user_message(tok, rng, half)},
                {"role": "assistant", "content": data.assistant_message(tok, rng, half, name)}] if history_tokens > 0 else []
        users.append({"items": items, "hist": hist})
    sessions = []
    for i in range(n_requests):
        u = users[rng.randrange(n_users)]
        if u["items"] and rng.random() < change_prob:
            u["items"][rng.randrange(len(u["items"]))] = data.new_memory_item(rng)
        mem = data.render_memory(u["items"])
        parts = [persona, mem] if order == "char_first" else [mem, persona]
        sys_content = "\n\n".join(p for p in parts if p)
        msgs = [{"role": "system", "content": sys_content}] + list(u["hist"]) + \
               [{"role": "user", "content": data.user_message(tok, rng, user_tokens)}]
        ids = tok.render_chat(msgs)
        if _fits(ids, max_tokens, ctx_limit):
            sessions.append([ReqSpec(ids, max_tokens, group, {"workload": "memory", "order": order})])
    return sessions


WORKLOADS = {"fixed": fixed, "roleplay": roleplay, "multiturn": multiturn, "memory": memory}


def build(tok, workload: str, n_requests: int, max_tokens: int, seed: int,
          ctx_limit: int | None = None, group: str = "fg", **args) -> list[Session]:
    if workload not in WORKLOADS:
        raise SystemExit(f"unknown workload {workload!r}; available: {sorted(WORKLOADS)}")
    sessions = WORKLOADS[workload](tok, n_requests, max_tokens, seed, ctx_limit=ctx_limit, group=group, **args)
    return _take(sessions, n_requests)
