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
    def run(self, seqs: list[Sequence], num_feed: list[int] | None = None) -> torch.Tensor:
        """Feed each sequence its next num_feed uncached tokens (default: all of them);
        return the logits after each one's last fed token [B, V] (fp32).

        Block tables must already cover every token being fed (the scheduler did that).
        Advances each sequence's num_cached.

        A step that mixes decodes (1 token) with prompt chunks runs as two forward passes:
        the batch is right-padded to its longest row, so packing 64 one-token rows next to
        a 512-token chunk would compute 64x512 positions.
        """
        if num_feed is None:
            num_feed = [s.num_tokens - s.num_cached for s in seqs]
        dec = [i for i, n in enumerate(num_feed) if n == 1]
        rest = [i for i, n in enumerate(num_feed) if n != 1]
        if not dec or not rest:
            return self._forward(seqs, num_feed)
        out = torch.empty((len(seqs), self.model.cfg.vocab_size), device=self.device)
        for idx in (dec, rest):
            out[idx] = self._forward([seqs[i] for i in idx], [num_feed[i] for i in idx])
        return out

    def _forward(self, seqs: list[Sequence], num_new: list[int]) -> torch.Tensor:
        feeds = [
            s.all_tokens[s.num_cached : s.num_cached + n]
            for s, n in zip(seqs, num_new, strict=True)
        ]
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
