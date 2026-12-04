"""Iteration-level (continuous) batching scheduler.

Called once per engine step. It decides which sequences run in the next forward pass:

1. **Prefill priority.** If requests are waiting, admit them in FCFS order while their
   KV blocks fit (keeping a small watermark of free blocks for running sequences to grow
   into) and run a prefill-only step for them. Running sequences sit out that one step.
2. **Otherwise decode** every running sequence by one token. A sequence crossing a block
   boundary needs a new block; if none is free, preempt the most recently admitted
   running sequence (free its blocks, push it to the front of the queue to recompute
   later) until the allocation fits.

Strict FCFS: if the head of the queue doesn't fit, nobody behind it is admitted (no
starvation of long prompts, at some cost in utilization).
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

from minillm.kv.block_manager import BlockManager
from minillm.sequence import Sequence, Status


@dataclass
class ScheduledStep:
    seqs: list[Sequence]
    is_prefill: bool


@dataclass
class SchedulerConfig:
    max_num_seqs: int = 64  # running sequences at once
    max_prefill_tokens: int = 4096  # tokens per prefill step (bounds activation memory)
    watermark: float = 0.01  # fraction of blocks kept free at admission


class Scheduler:
    def __init__(self, blocks: BlockManager, cfg: SchedulerConfig | None = None) -> None:
        self.blocks = blocks
        self.cfg = cfg or SchedulerConfig()
        self.waiting: deque[Sequence] = deque()
        self.running: list[Sequence] = []  # in admission order
        self.num_preemptions = 0
        self._watermark_blocks = int(self.cfg.watermark * blocks.num_blocks)

    def add(self, seq: Sequence) -> None:
        self.waiting.append(seq)

    def has_work(self) -> bool:
        return bool(self.waiting or self.running)

    def schedule(self) -> tuple[ScheduledStep | None, list[Sequence]]:
        """Return (step to run or None, sequences that finished without running)."""
        rejected = self._reject_impossible()
        admitted = self._admit()
        if admitted:
            return ScheduledStep(admitted, is_prefill=True), rejected
        if self.running:
            return ScheduledStep(self._schedule_decode(), is_prefill=False), rejected
        return None, rejected

    def finish(self, seq: Sequence, reason: str) -> None:
        """Mark finished and release its blocks (called by the engine)."""
        seq.status = Status.FINISHED
        seq.finish_reason = reason
        self.blocks.free_table(seq.block_table)
        if seq in self.running:
            self.running.remove(seq)
        elif seq in self.waiting:
            self.waiting.remove(seq)

    # ------------------------------------------------------------------------------------

    def _reject_impossible(self) -> list[Sequence]:
        """A request that can't fit even in an empty pool would block the queue forever."""
        rejected = []
        usable = self.blocks.num_blocks - self._watermark_blocks
        while self.waiting and self.blocks.blocks_needed(self.waiting[0].num_tokens) > usable:
            seq = self.waiting[0]
            self.finish(seq, "length")
            rejected.append(seq)
        return rejected

    def _admit(self) -> list[Sequence]:
        admitted: list[Sequence] = []
        budget = self.cfg.max_prefill_tokens
        while self.waiting and len(self.running) < self.cfg.max_num_seqs:
            seq = self.waiting[0]
            n_new = seq.num_tokens - seq.num_cached
            if admitted and n_new > budget:
                break  # (a single over-budget prompt still runs alone)
            extra = self.blocks.extra_blocks_needed(seq.block_table, seq.num_tokens)
            if extra > self.blocks.num_free - self._watermark_blocks:
                break
            self.waiting.popleft()
            self.blocks.grow(seq.block_table, seq.num_tokens)
            seq.status = Status.RUNNING
            self.running.append(seq)
            admitted.append(seq)
            budget -= n_new
        return admitted

    def _schedule_decode(self) -> list[Sequence]:
        """Grow every running sequence by one slot, preempting from the back if needed."""
        queue = deque(self.running)
        scheduled: list[Sequence] = []
        while queue:
            seq = queue.popleft()
            # num_tokens already counts the just-sampled token whose K/V this step writes.
            while not self.blocks.can_grow(seq.block_table, seq.num_tokens):
                if queue:
                    self._preempt(queue.pop())
                elif self.blocks.num_used == len(seq.block_table):
                    # It holds the entire pool and still can't grow: give up on it.
                    self.finish(seq, "length")
                    break
                else:
                    self._preempt(seq)
                    break
            if seq.status is Status.RUNNING:
                self.blocks.grow(seq.block_table, seq.num_tokens)
                scheduled.append(seq)
        self.running = scheduled
        return list(scheduled)  # a copy: finish() mutates self.running while the engine iterates

    def _preempt(self, seq: Sequence) -> None:
        """Recompute-style preemption: drop the KV, requeue at the front."""
        self.blocks.free_table(seq.block_table)
        seq.num_cached = 0
        seq.status = Status.PREEMPTED
        seq.num_preemptions += 1
        self.num_preemptions += 1
        self.running.remove(seq)
        self.waiting.appendleft(seq)
