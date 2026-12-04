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
