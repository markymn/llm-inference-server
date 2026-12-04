"""Paged attention in plain PyTorch: scatter new K/V into blocks, gather them back.

One forward step runs a batch of B sequences laid out as [B, T] (right-padded; T is the
largest number of *new* tokens any sequence brings this step: prompt length for prefill,
1 for decode). For sequence b:
    context_lens[b]  tokens already in the cache before this step
    num_new[b]       new tokens this step (rows are padded after num_new[b])
Its total length after the step is context_lens[b] + num_new[b].

All of this is computed once per step (`PagedBatch`) and reused by all layers.

Cost note: the gather materializes each sequence's whole K/V history per layer per step.
That is the price of a pure-PyTorch version; a fused paged-attention kernel reads the
blocks in place instead (optional M8 work).
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from minillm.attention.common import gqa_attention
from minillm.kv.paged_cache import PagedKVPool


@dataclass
class PagedBatch:
    block_tables: torch.Tensor  # [B, max_blocks] long, padded with 0 (masked out below)
    write_rows: torch.Tensor  # [N] batch row of each real new token
    write_cols: torch.Tensor  # [N] column (0..T-1) of each real new token
    write_blocks: torch.Tensor  # [N] block id it is stored in
    write_offsets: torch.Tensor  # [N] offset inside that block
    mask: torch.Tensor  # [B, 1, T, S] bool, S = max_blocks * block_size
    last_cols: torch.Tensor  # [B] column of each row's last new token (for logits)

    @classmethod
    def build(
        cls,
        block_tables: list[list[int]],
        context_lens: list[int],
        num_new: list[int],
        block_size: int,
        device: torch.device,
    ) -> PagedBatch:
        b = len(block_tables)
        t = max(num_new)
        max_blocks = max(len(bt) for bt in block_tables)
        tables = torch.zeros((b, max_blocks), dtype=torch.long)
        rows, cols, blocks, offsets = [], [], [], []
        for i, (bt, ctx, n) in enumerate(zip(block_tables, context_lens, num_new, strict=True)):
            assert len(bt) * block_size >= ctx + n, "block table too small"
            tables[i, : len(bt)] = torch.tensor(bt, dtype=torch.long)
            for j in range(n):
                pos = ctx + j
                rows.append(i)
                cols.append(j)
                blocks.append(bt[pos // block_size])
                offsets.append(pos % block_size)

        s = max_blocks * block_size
        ctx_t = torch.tensor(context_lens)[:, None, None]  # [B, 1, 1]
        total = ctx_t + torch.tensor(num_new)[:, None, None]
        q_pos = ctx_t + torch.arange(t)[None, :, None]  # absolute position of each query
        k_pos = torch.arange(s)[None, None, :]
        # Causal and inside the sequence. Padding queries (col >= num_new) still see key 0,
        # so their softmax is finite; their outputs are never used or written to the cache.
        mask = (k_pos <= q_pos) & (k_pos < total)

        def lt(x: list[int]) -> torch.Tensor:
            return torch.tensor(x, dtype=torch.long, device=device)

        return cls(
            block_tables=tables.to(device),
            write_rows=lt(rows),
            write_cols=lt(cols),
            write_blocks=lt(blocks),
            write_offsets=lt(offsets),
            mask=mask[:, None].to(device),
            last_cols=lt([n - 1 for n in num_new]),
        )


class PagedKVBackend:
    """KVBackend that stores K/V in a PagedKVPool according to a PagedBatch."""

    def __init__(self, pool: PagedKVPool, batch: PagedBatch) -> None:
        self.pool = pool
        self.batch = batch

    def attend(self, layer: int, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        meta, cache = self.batch, self.pool.kv[layer]  # cache: [blocks, 2, BS, KVH, D]
        # 1) Scatter the real new tokens' K/V into their slots. k[rows, :, cols] is [N, KVH, D].
        cache[meta.write_blocks, 0, meta.write_offsets] = k[meta.write_rows, :, meta.write_cols]
        cache[meta.write_blocks, 1, meta.write_offsets] = v[meta.write_rows, :, meta.write_cols]

        # 2) Gather each sequence's blocks in table order. [B, nblk, BS, KVH, D] is already
        #    [B, S, KVH, D] in memory, so the view and transpose below copy nothing.
        bsz, nblk = meta.block_tables.shape
        _, _, bs, kvh, d = cache.shape
        keys = cache[:, 0][meta.block_tables].view(bsz, nblk * bs, kvh, d).transpose(1, 2)
        values = cache[:, 1][meta.block_tables].view(bsz, nblk * bs, kvh, d).transpose(1, 2)

        # 3) Ordinary masked attention over the gathered history.
        return gqa_attention(q, keys, values, meta.mask)
