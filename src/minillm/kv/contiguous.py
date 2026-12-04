"""Contiguous KV cache: one preallocated [max_len] slab per sequence.

This is the naive design that paging (kv/block_manager.py) later replaces: every
sequence reserves max_len slots up front whether it uses them or not.
"""

from __future__ import annotations

import torch

from minillm.attention.common import gqa_attention
from minillm.config import ModelConfig


class ContiguousKVCache:
    def __init__(
        self,
        cfg: ModelConfig,
        batch_size: int,
        max_len: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> None:
        shape = (cfg.num_hidden_layers, batch_size, cfg.num_key_value_heads, max_len, cfg.head_dim)
        self.k = torch.zeros(shape, device=device, dtype=dtype)
        self.v = torch.zeros(shape, device=device, dtype=dtype)
        # valid[b, s]: slot s of row b holds a real token (False for left padding).
        self.valid = torch.zeros((batch_size, max_len), device=device, dtype=torch.bool)
        self.max_len = max_len
        self.length = 0  # slots filled so far (same for every row: rows are left-padded)
        self._start = 0

    def begin_step(self, valid_new: torch.Tensor) -> None:
        """Reserve slots for the next forward call. valid_new: [B, T] bool."""
        t = valid_new.shape[1]
        if self.length + t > self.max_len:
            raise RuntimeError("contiguous KV cache is full")
        self._start = self.length
        self.length += t
        self.valid[:, self._start : self.length] = valid_new

    def attend(self, layer: int, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        start, end = self._start, self.length
        self.k[layer, :, :, start:end] = k
        self.v[layer, :, :, start:end] = v
        keys, values = self.k[layer, :, :, :end], self.v[layer, :, :, :end]

        q_slot = torch.arange(start, end, device=q.device)[:, None]  # [T, 1]
        k_slot = torch.arange(end, device=q.device)[None, :]  # [1, S]
        causal = k_slot <= q_slot  # [T, S]
        mask = causal & self.valid[:, None, :end]  # [B, T, S]
        # Padding queries would otherwise see no keys (softmax of all -inf = NaN, which then
        # leaks into the cache). Let every query see its own slot; its output is discarded.
        mask = mask | (k_slot == q_slot)
        return gqa_attention(q, keys, values, mask[:, None])
