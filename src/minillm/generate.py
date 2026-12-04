"""Reference generation loops on top of the contiguous KV cache (milestones M1-M2).

The serving engine (engine.py) replaces these; they stay as a simple, readable reference.
"""

from __future__ import annotations

import torch

from minillm.kv.contiguous import ContiguousKVCache
from minillm.model.qwen2 import Qwen2ForCausalLM


@torch.inference_mode()
def greedy_generate(
    model: Qwen2ForCausalLM,
    prompt_ids: list[int],
    max_new_tokens: int,
    stop_ids: tuple[int, ...] = (),
) -> list[int]:
    """Greedy decoding for a single prompt. Output includes the stop token if hit."""
    device = next(model.parameters()).device
    dtype = next(model.parameters()).dtype
    cache = ContiguousKVCache(model.cfg, 1, len(prompt_ids) + max_new_tokens, device, dtype)

    ids = torch.tensor([prompt_ids], device=device)
    positions = torch.arange(len(prompt_ids), device=device)[None]
    out: list[int] = []
    for _ in range(max_new_tokens):
        cache.begin_step(torch.ones_like(ids, dtype=torch.bool))
        hidden = model(ids, positions, cache)
        next_id = int(model.logits(hidden[:, -1]).argmax(-1))
        out.append(next_id)
        if next_id in stop_ids:
            break
        ids = torch.tensor([[next_id]], device=device)
        positions = positions[:, -1:] + 1
    return out
