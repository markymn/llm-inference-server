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

Chunked prefill (M8, opt-in): each step has a token budget. Every running sequence that
is decoding gets its 1 token first, then sequences part-way through their prompt get the
next chunk, then new requests are admitted with whatever budget is left. Decodes never sit
out a step, and no step carries more than the budget's worth of prefill.

With a prefix cache (M6): an admitted sequence first reuses the blocks of its longest
cached prefix and only prefills the rest; finished/aborted/preempted sequences donate
their full blocks to the cache; allocation evicts unused cached blocks (LRU) when the
free list runs short.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

from minillm.kv.block_manager import BlockManager
from minillm.kv.radix_cache import RadixCache
from minillm.sequence import Sequence, Status


@dataclass
class ScheduledStep:
    seqs: list[Sequence]
    is_prefill: bool  # any sequence in the step is (part-)prefilling
    num_feed: list[int] = field(default_factory=list)  # tokens to feed per sequence

    def __post_init__(self) -> None:
        if not self.num_feed:  # default: everything not yet cached
            self.num_feed = [s.num_tokens - s.num_cached for s in self.seqs]


@dataclass
class SchedulerConfig:
    max_num_seqs: int = 64  # running sequences at once
    max_prefill_tokens: int = 4096  # tokens per prefill step (bounds activation memory)
    watermark: float = 0.01  # fraction of blocks kept free at admission
    chunked_prefill: bool = False  # M8: mix decodes and prompt chunks under a token budget
    max_num_batched_tokens: int = 512  # the per-step token budget when chunked_prefill


class Scheduler:
    def __init__(
        self,
        blocks: BlockManager,
        cfg: SchedulerConfig | None = None,
        cache: RadixCache | None = None,
    ) -> None:
        self.blocks = blocks
        self.cache = cache
        self.cfg = cfg or SchedulerConfig()
        self.prefix_query_tokens = 0  # prompt tokens looked up in the prefix cache
        self.prefix_hit_tokens = 0  # ... of which were found (prefill skipped)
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
        if self.cfg.chunked_prefill:
            return self._schedule_chunked(), rejected
        admitted = [s for s, _ in self._admit(self.cfg.max_prefill_tokens, chunked=False)]
        if admitted:
            return ScheduledStep(admitted, is_prefill=True), rejected
        if self.running:
            return ScheduledStep(self._schedule_decode(), is_prefill=False), rejected
        return None, rejected

    def finish(self, seq: Sequence, reason: str) -> None:
        """Mark finished and release its blocks (called by the engine)."""
        seq.status = Status.FINISHED
        seq.finish_reason = reason
        self._release(seq)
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

    @property
    def prefix_hit_rate(self) -> float:
        return self.prefix_hit_tokens / max(1, self.prefix_query_tokens)

    def _schedule_chunked(self) -> ScheduledStep | None:
        preemptions = self.num_preemptions
        # Grow blocks for decodes (part-prefilled sequences already own all of theirs, so
        # this is a no-op for them), preempting from the back if the pool is short.
        running = self._schedule_decode() if self.running else []
        budget = self.cfg.max_num_batched_tokens
        seqs, feed = [], []
        for s in running:  # decodes first: they never wait
            if s.num_tokens - s.num_cached == 1:
                seqs.append(s)
                feed.append(1)
                budget -= 1
        for s in running:  # then continue part-way prompts, oldest first
            left = s.num_tokens - s.num_cached
            if left > 1 and budget > 0:
                seqs.append(s)
                feed.append(min(left, budget))
                budget -= feed[-1]
        if self.num_preemptions == preemptions:  # don't readmit what we just evicted
            for s, n in self._admit(budget, chunked=True):
                seqs.append(s)
                feed.append(n)
        if not seqs:
            return None
        is_prefill = any(s.num_tokens - s.num_cached > 1 for s in seqs)
        return ScheduledStep(seqs, is_prefill, feed)

    def _admit(self, budget: int, chunked: bool) -> list[tuple[Sequence, int]]:
        """Admit waiting sequences FCFS; return (sequence, tokens to feed this step)."""
        admitted: list[tuple[Sequence, int]] = []
        while self.waiting and len(self.running) < self.cfg.max_num_seqs:
            if chunked and budget <= 0:
                break
            seq = self.waiting[0]
            self._match_prefix(seq)
            n_new = seq.num_tokens - seq.num_cached
            extra = self.blocks.extra_blocks_needed(seq.block_table, seq.num_tokens)
            if (not chunked and admitted and n_new > budget) or not self._ensure_free(
                extra + self._watermark_blocks
            ):
                # (a single over-budget prompt still runs alone) Undo the match; the
                # blocks stay in the cache, and we'll match again next time.
                self.blocks.free_table(seq.block_table)
                seq.num_cached = 0
                break
            if self.cache is not None:
                self.prefix_query_tokens += seq.num_tokens
                self.prefix_hit_tokens += seq.num_cached
            self.waiting.popleft()
            self.blocks.grow(seq.block_table, seq.num_tokens)
            seq.status = Status.RUNNING
            self.running.append(seq)
            n_feed = min(n_new, budget) if chunked else n_new
            admitted.append((seq, n_feed))
            budget -= n_feed
        return admitted

    def _schedule_decode(self) -> list[Sequence]:
        """Grow every running sequence by one slot, preempting from the back if needed."""
        queue = deque(self.running)
        scheduled: list[Sequence] = []
        while queue:
            seq = queue.popleft()
            # num_tokens already counts the just-sampled token whose K/V this step writes.
            while not self._ensure_free(
                self.blocks.extra_blocks_needed(seq.block_table, seq.num_tokens)
            ):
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
        """Recompute-style preemption: drop the KV, requeue at the front.

        With a prefix cache the full blocks are donated to it first, so if they survive
        eviction until the sequence resumes, "recompute" turns into a cache hit."""
        self._release(seq)
        seq.status = Status.PREEMPTED
        seq.num_preemptions += 1
        self.num_preemptions += 1
        self.running.remove(seq)
        self.waiting.appendleft(seq)

    # --- KV ownership --------------------------------------------------------------------

    def _match_prefix(self, seq: Sequence) -> None:
        """Point a not-yet-allocated sequence's block table at its cached prefix."""
        if self.cache is None or seq.block_table:
            return
        # Leave at least one token to feed: the model must produce next-token logits.
        blocks = self.cache.match(seq.all_tokens[: seq.num_tokens - 1])
        for b in blocks:
            self.blocks.incref(b)  # pin them before any eviction can run
        seq.block_table = blocks
        seq.num_cached = len(blocks) * self.blocks.block_size

    def _ensure_free(self, n: int) -> bool:
        """Make n blocks free, evicting unused cached prefixes if needed."""
        if self.blocks.num_free < n and self.cache is not None:
            self.cache.evict(n - self.blocks.num_free)
        return self.blocks.num_free >= n

    def cache_computed(self, seqs: list[Sequence]) -> None:
        """Publish freshly prefilled blocks to the prefix cache while the sequences run.

        Without this, a prefix becomes shareable only when its sequence finishes, so
        requests that arrive together (e.g. a burst sharing one system prompt) all
        recompute it. The cache takes its own ref; the sequence keeps its own.
        """
        if self.cache is None:
            return
        bs = self.blocks.block_size
        for seq in seqs:
            k = seq.num_cached // bs
            self.cache.insert(seq.all_tokens[: k * bs], seq.block_table[:k])

    def _release(self, seq: Sequence) -> None:
        """Give up a sequence's blocks; its full, computed blocks go into the cache."""
        if self.cache is not None:
            k = seq.num_cached // self.blocks.block_size
            self.cache.insert(seq.all_tokens[: k * self.blocks.block_size], seq.block_table[:k])
        self.blocks.free_table(seq.block_table)
        seq.num_cached = 0
