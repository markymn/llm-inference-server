"""Block allocator for the paged KV cache (pure bookkeeping, no tensors).

The KV pool is split into fixed-size blocks of `block_size` token slots. A sequence owns
a *block table*: the list of block ids holding its tokens in order, so token i lives in
block `table[i // block_size]` at offset `i % block_size`. Blocks need not be contiguous,
so there is no external fragmentation; the only waste is the unfilled tail of each
sequence's last block (< block_size slots per sequence).

Blocks are reference counted so the prefix cache (M6) can share one block between many
sequences. A block returns to the free list when its count drops to zero.
"""

from __future__ import annotations

from collections import deque


class OutOfBlocks(Exception):
    pass


class BlockManager:
    def __init__(self, num_blocks: int, block_size: int) -> None:
        if num_blocks <= 0 or block_size <= 0:
            raise ValueError("num_blocks and block_size must be positive")
        self.num_blocks = num_blocks
        self.block_size = block_size
        self._free: deque[int] = deque(range(num_blocks))
        self.ref_counts = [0] * num_blocks

    # --- primitives -------------------------------------------------------------------

    @property
    def num_free(self) -> int:
        return len(self._free)

    @property
    def num_used(self) -> int:
        return self.num_blocks - len(self._free)

    def allocate(self) -> int:
        if not self._free:
            raise OutOfBlocks
        block = self._free.popleft()
        assert self.ref_counts[block] == 0
        self.ref_counts[block] = 1
        return block

    def incref(self, block: int) -> None:
        assert self.ref_counts[block] > 0, f"incref on free block {block}"
        self.ref_counts[block] += 1

    def decref(self, block: int) -> None:
        assert self.ref_counts[block] > 0, f"double free of block {block}"
        self.ref_counts[block] -= 1
        if self.ref_counts[block] == 0:
            self._free.append(block)

    # --- block tables ------------------------------------------------------------------

    def blocks_needed(self, num_tokens: int) -> int:
        return -(-num_tokens // self.block_size)  # ceil division

    def extra_blocks_needed(self, table: list[int], num_tokens: int) -> int:
        return max(0, self.blocks_needed(num_tokens) - len(table))

    def can_grow(self, table: list[int], num_tokens: int) -> bool:
        return self.extra_blocks_needed(table, num_tokens) <= self.num_free

    def grow(self, table: list[int], num_tokens: int) -> None:
        """Extend `table` in place so it can hold `num_tokens` tokens. All-or-nothing."""
        extra = self.extra_blocks_needed(table, num_tokens)
        if extra > self.num_free:
            raise OutOfBlocks
        table.extend(self.allocate() for _ in range(extra))

    def free_table(self, table: list[int]) -> None:
        for block in table:
            self.decref(block)
        table.clear()

    def slot(self, table: list[int], pos: int) -> tuple[int, int]:
        """(block id, offset) holding token position `pos` of a sequence."""
        return table[pos // self.block_size], pos % self.block_size

    # --- reporting ---------------------------------------------------------------------

    def utilization(self, tokens_stored: int) -> float:
        """Fraction of allocated slots that hold a token (1.0 = no internal waste)."""
        used_slots = self.num_used * self.block_size
        return tokens_stored / used_slots if used_slots else 1.0
