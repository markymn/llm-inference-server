"""Runs one forward pass for a scheduled batch of sequences on the paged KV cache."""

from __future__ import annotations

import torch

from minillm.attention.paged import PagedBatch, PagedKVBackend
from minillm.kv.paged_cache import PagedKVPool
from minillm.model.qwen2 import Qwen2ForCausalLM
from minillm.sequence import Sequence


class ModelRunner:
    def __init__(self, model: Qwen2ForCausalLM, pool: PagedKVPool) -> None:
        self.model = model
        self.pool = pool
        self.device = next(model.parameters()).device

    @torch.inference_mode()
    def run(self, seqs: list[Sequence]) -> torch.Tensor:
        """Feed each sequence's uncached tokens; return next-token logits [B, V] (fp32).

        Block tables must already cover every token being fed (the scheduler did that).
        Advances each sequence's num_cached.
        """
        feeds = [s.uncached_tokens for s in seqs]
        num_new = [len(f) for f in feeds]
        t = max(num_new)
        ids = torch.zeros((len(seqs), t), dtype=torch.long)
        pos = torch.zeros((len(seqs), t), dtype=torch.long)
        for r, (s, f) in enumerate(zip(seqs, feeds, strict=True)):
            ids[r, : len(f)] = torch.tensor(f)
            pos[r, : len(f)] = torch.arange(s.num_cached, s.num_cached + len(f))
        batch = PagedBatch.build(
            [s.block_table for s in seqs],
            [s.num_cached for s in seqs],
            num_new,
            self.pool.block_size,
            self.device,
        )
        hidden = self.model(
            ids.to(self.device), pos.to(self.device), PagedKVBackend(self.pool, batch)
        )
        last = hidden[torch.arange(len(seqs), device=self.device), batch.last_cols]
        for s, n in zip(seqs, num_new, strict=True):
            s.num_cached += n
        return self.model.logits(last)
