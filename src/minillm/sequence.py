"""A request's state as it moves through the engine."""

from __future__ import annotations

import enum
import itertools
from dataclasses import dataclass, field


class Status(enum.Enum):
    WAITING = "waiting"  # never scheduled yet
    RUNNING = "running"  # holds KV blocks, decoding
    PREEMPTED = "preempted"  # blocks were taken back; will recompute its KV when resumed
    FINISHED = "finished"


@dataclass
class SamplingParams:
    max_tokens: int = 16
    temperature: float = 0.0  # 0 => greedy
    top_p: float = 1.0
    top_k: int = 0  # 0 => disabled
    stop_token_ids: tuple[int, ...] = ()
    ignore_eos: bool = False  # benchmarks: always generate exactly max_tokens
    seed: int | None = None


_ids = itertools.count()


@dataclass
class Sequence:
    prompt_ids: list[int]
    params: SamplingParams
    request_id: str = field(default_factory=lambda: f"req-{next(_ids)}")
    output_ids: list[int] = field(default_factory=list)
    status: Status = Status.WAITING
    block_table: list[int] = field(default_factory=list)
    num_cached: int = 0  # leading tokens of all_tokens whose K/V are in the cache
    finish_reason: str | None = None  # "stop" | "length" | "abort"
    num_preemptions: int = 0

    @property
    def all_tokens(self) -> list[int]:
        return self.prompt_ids + self.output_ids

    @property
    def num_tokens(self) -> int:
        return len(self.prompt_ids) + len(self.output_ids)

    @property
    def uncached_tokens(self) -> list[int]:
        """Tokens to feed in the next forward pass: whole prompt for a fresh prefill, the
        prompt plus everything generated so far after a preemption, else the last token."""
        return self.all_tokens[self.num_cached :]

    @property
    def is_finished(self) -> bool:
        return self.status is Status.FINISHED
