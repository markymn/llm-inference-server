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


@torch.inference_mode()
def greedy_generate_batch(
    model: Qwen2ForCausalLM,
    prompts: list[list[int]],
    max_new_tokens: int,
    stop_ids: tuple[int, ...] = (),
    pad_id: int = 0,
) -> list[list[int]]:
    """Static batching: left-pad all prompts, decode the whole batch in lockstep.

    The batch runs until every row has stopped (or max_new_tokens). Rows that stopped
    early keep computing (their outputs are discarded) -- the waste continuous batching
    removes.
    """
    device = next(model.parameters()).device
    dtype = next(model.parameters()).dtype
    b, t = len(prompts), max(len(p) for p in prompts)
    pads = [t - len(p) for p in prompts]

    ids = torch.tensor(
        [[pad_id] * n + p for n, p in zip(pads, prompts, strict=True)], device=device
    )
    valid = torch.tensor(
        [[False] * n + [True] * len(p) for n, p in zip(pads, prompts, strict=True)]
    )
    valid = valid.to(device)
    # Each row's positions start at 0 on its first real token (pad slots get 0; masked anyway).
    positions = (valid.long().cumsum(-1) - 1).clamp(min=0)

    cache = ContiguousKVCache(model.cfg, b, t + max_new_tokens, device, dtype)
    outs: list[list[int]] = [[] for _ in range(b)]
    done = [False] * b
    for _ in range(max_new_tokens):
        cache.begin_step(valid)
        hidden = model(ids, positions, cache)
        next_ids = model.logits(hidden[:, -1]).argmax(-1)  # [B]
        for i, tok in enumerate(next_ids.tolist()):
            if not done[i]:
                outs[i].append(tok)
                done[i] = tok in stop_ids
        if all(done):
            break
        ids = next_ids[:, None]
        positions = positions[:, -1:] + 1
        valid = torch.ones((b, 1), dtype=torch.bool, device=device)
    return outs
