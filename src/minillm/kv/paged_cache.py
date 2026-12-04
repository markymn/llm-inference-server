"""The physical KV pool: one preallocated tensor holding every block of every layer."""

from __future__ import annotations

import torch

from minillm.config import ModelConfig


class PagedKVPool:
    """kv[layer, block, 0 or 1 (= K or V), kv_head, offset, head_dim]."""

    def __init__(
        self,
        cfg: ModelConfig,
        num_blocks: int,
        block_size: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> None:
        self.block_size = block_size
        self.num_blocks = num_blocks
        shape = (
            cfg.num_hidden_layers,
            num_blocks,
            2,
            cfg.num_key_value_heads,
            block_size,
            cfg.head_dim,
        )
        self.kv = torch.zeros(shape, device=device, dtype=dtype)

    @staticmethod
    def bytes_per_block(cfg: ModelConfig, block_size: int, dtype: torch.dtype) -> int:
        elem = torch.empty((), dtype=dtype).element_size()
        return (
            cfg.num_hidden_layers * 2 * cfg.num_key_value_heads * block_size * cfg.head_dim * elem
        )
