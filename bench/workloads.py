"""Deterministic benchmark workloads.

Prompts are built from a fixed word list with a seeded RNG and cut to an exact token
length, so every engine (HF baseline, ours with/without caching) sees identical token IDs.
"""

from __future__ import annotations

import random
from dataclasses import dataclass

from tokenizers import Tokenizer

_WORDS = [
    "the",
    "of",
    "and",
    "to",
    "in",
    "is",
    "was",
    "for",
    "on",
    "that",
    "with",
    "as",
    "by",
    "at",
    "from",
    "his",
    "her",
    "an",
    "were",
    "are",
    "which",
    "this",
    "be",
    "has",
    "had",
    "it",
    "not",
    "or",
    "have",
    "one",
    "their",
    "they",
    "its",
    "but",
    "first",
    "new",
    "two",
    "been",
    "other",
    "after",
    "who",
    "time",
    "system",
    "model",
    "memory",
    "cache",
    "block",
    "token",
    "request",
    "server",
    "batch",
    "latency",
    "throughput",
    "kernel",
    "attention",
    "layer",
    "river",
    "city",
    "music",
    "history",
    "science",
    "market",
    "garden",
    "window",
    "question",
    "answer",
    "explain",
    "describe",
    "summarize",
    "compare",
    "write",
    "list",
    "story",
    "poem",
    "letter",
    "report",
    "reason",
    "because",
]


@dataclass
class BenchRequest:
    prompt_ids: list[int]
    max_tokens: int
    arrival_s: float = 0.0  # offset from benchmark start (used by the open-loop generator)


def _prompt_of_len(tok: Tokenizer, n_tokens: int, rng: random.Random) -> list[int]:
    words = [rng.choice(_WORDS) for _ in range(n_tokens * 2)]
    ids = tok.encode(" ".join(words)).ids
    assert len(ids) >= n_tokens
    return ids[:n_tokens]


def mixed_workload(
    tok: Tokenizer,
    n: int,
    prompt_len: tuple[int, int] = (32, 512),
    output_len: tuple[int, int] = (16, 256),
    seed: int = 0,
) -> list[BenchRequest]:
    """Workload (a): independent requests with uniformly random prompt/output lengths."""
    rng = random.Random(seed)
    return [
        BenchRequest(
            prompt_ids=_prompt_of_len(tok, rng.randint(*prompt_len), rng),
            max_tokens=rng.randint(*output_len),
        )
        for _ in range(n)
    ]


def chat_workload(
    tok: Tokenizer,
    n_conversations: int,
    turns: int = 4,
    system_len: int = 512,
    user_len: tuple[int, int] = (16, 64),
    reply_len: int = 64,
    output_len: tuple[int, int] = (32, 128),
    seed: int = 0,
) -> list[BenchRequest]:
    """Workload (b): multi-turn chats that all share one long system prompt.

    Turn k's prompt = system + (user, assistant) * (k-1) + user. The assistant history is
    synthetic (fixed random text of reply_len tokens), so turn k+1 shares turn k's whole
    *prompt* as a prefix (not its generated output). Requests are ordered turn by turn
    (all first turns, then all second turns, ...) so a turn arrives after earlier ones.
    """
    rng = random.Random(seed)
    system = _prompt_of_len(tok, system_len, rng)
    histories = [list(system) for _ in range(n_conversations)]
    reqs: list[BenchRequest] = []
    for _ in range(turns):
        for h in histories:
            h += _prompt_of_len(tok, rng.randint(*user_len), rng)
            reqs.append(BenchRequest(prompt_ids=list(h), max_tokens=rng.randint(*output_len)))
            h += _prompt_of_len(tok, reply_len, rng)
    return reqs


def make_workload(
    name: str, tok: Tokenizer, num_requests: int, rate: float, seed: int = 0
) -> list[BenchRequest]:
    """Build a named workload and stamp Poisson arrival times (rate in req/s; 0 = all at t=0)."""
    if name == "mixed":
        reqs = mixed_workload(tok, num_requests, seed=seed)
    elif name == "chat":
        turns = 4
        reqs = chat_workload(tok, max(1, num_requests // turns), turns=turns, seed=seed)
    else:
        raise ValueError(f"unknown workload {name!r}")
    rng = random.Random(seed + 1)
    t = 0.0
    for r in reqs:
        if rate > 0:
            t += rng.expovariate(rate)
        r.arrival_s = t
    return reqs
