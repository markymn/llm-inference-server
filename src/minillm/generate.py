"""Reference generation loops on top of the contiguous KV cache (milestones M1-M2).

The serving engine (engine.py) replaces these; they stay as a simple, readable reference.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from minillm.attention.paged import PagedBatch, PagedKVBackend
from minillm.kv.block_manager import BlockManager
from minillm.kv.contiguous import ContiguousKVCache
from minillm.kv.paged_cache import PagedKVPool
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


@dataclass
class PagedStats:
    block_size: int
    peak_blocks_used: int = 0
    tokens_at_peak: int = 0  # tokens stored when peak_blocks_used was reached

    @property
    def utilization(self) -> float:
        """Fraction of slots in allocated blocks that hold a token, at peak usage."""
        return self.tokens_at_peak / max(1, self.peak_blocks_used * self.block_size)


@torch.inference_mode()
def paged_generate_batch(
    model: Qwen2ForCausalLM,
    prompts: list[list[int]],
    max_new_tokens: int,
    pool: PagedKVPool,
    blocks: BlockManager,
    stop_ids: tuple[int, ...] = (),
) -> tuple[list[list[int]], PagedStats]:
    """Greedy decoding of a fixed set of prompts on the paged KV cache.

    One prefill step for all prompts, then decode steps. A sequence that finishes leaves
    the batch immediately and its blocks go back to the free list.
    Raises OutOfBlocks if the pool is too small (the M4 scheduler handles that instead).
    """
    device = next(model.parameters()).device
    stats = PagedStats(block_size=blocks.block_size)
    tables: list[list[int]] = [[] for _ in prompts]
    lens = [0] * len(prompts)  # tokens stored in the cache per sequence
    outs: list[list[int]] = [[] for _ in prompts]
    active = list(range(len(prompts)))
    step_tokens = [list(p) for p in prompts]  # tokens to feed this step, per sequence

    while active:
        for i in active:
            blocks.grow(tables[i], lens[i] + len(step_tokens[i]))
        used = blocks.num_used
        if used > stats.peak_blocks_used:
            stored = sum(lens[i] + len(step_tokens[i]) for i in active)
            stats.peak_blocks_used, stats.tokens_at_peak = used, stored

        num_new = [len(step_tokens[i]) for i in active]
        t = max(num_new)
        ids = torch.zeros((len(active), t), dtype=torch.long)
        pos = torch.zeros((len(active), t), dtype=torch.long)
        for r, i in enumerate(active):
            n = num_new[r]
            ids[r, :n] = torch.tensor(step_tokens[i])
            pos[r, :n] = torch.arange(lens[i], lens[i] + n)
        batch = PagedBatch.build(
            [tables[i] for i in active],
            [lens[i] for i in active],
            num_new,
            blocks.block_size,
            device,
        )
        hidden = model(ids.to(device), pos.to(device), PagedKVBackend(pool, batch))
        last = hidden[torch.arange(len(active), device=device), batch.last_cols]
        next_ids = model.logits(last).argmax(-1).tolist()

        still_active = []
        for r, i in enumerate(active):
            lens[i] += num_new[r]
            tok = next_ids[r]
            outs[i].append(tok)
            if tok in stop_ids or len(outs[i]) >= max_new_tokens:
                blocks.free_table(tables[i])  # finished: release memory right away
            else:
                step_tokens[i] = [tok]
                still_active.append(i)
        active = still_active
    return outs, stats
