"""M3: greedy outputs on the paged KV cache are token-identical to HF."""

import random

import pytest
import torch
from model_fixtures import hf_greedy

from minillm.generate import paged_generate_batch
from minillm.kv.block_manager import BlockManager, OutOfBlocks
from minillm.kv.paged_cache import PagedKVPool

pytestmark = pytest.mark.model

MAX_NEW = 24


@pytest.fixture(scope="module")
def hf_outputs(hf_model, test_prompts):
    return [hf_greedy(hf_model, p, MAX_NEW) for p in test_prompts]


def make_cache(model, num_blocks, block_size, shuffle_seed=None):
    pool = PagedKVPool(model.cfg, num_blocks, block_size, torch.device("cpu"), torch.float32)
    bm = BlockManager(num_blocks, block_size)
    if shuffle_seed is not None:
        # Hand out blocks in random order so every sequence's blocks are scattered.
        order = list(bm._free)
        random.Random(shuffle_seed).shuffle(order)
        bm._free.clear()
        bm._free.extend(order)
    return pool, bm


@pytest.mark.parametrize("block_size", [16, 5, 1])
def test_paged_batch_matches_hf(our_model, test_prompts, hf_outputs, block_size):
    pool, bm = make_cache(our_model, num_blocks=4096, block_size=block_size, shuffle_seed=1)
    outs, stats = paged_generate_batch(
        our_model, test_prompts, MAX_NEW, pool, bm, our_model.cfg.eos_token_ids
    )
    for i, (got, exp) in enumerate(zip(outs, hf_outputs, strict=True)):
        assert got == exp, f"prompt {i} (len {len(test_prompts[i])}): {got} != {exp}"
    assert bm.num_free == bm.num_blocks, "blocks leaked"
    assert 0 < stats.utilization <= 1
    contiguous_slots = len(test_prompts) * (max(map(len, test_prompts)) + MAX_NEW)  # M2 cache
    print(
        f"block_size={block_size}: peak {stats.peak_blocks_used} blocks for "
        f"{stats.tokens_at_peak} tokens, utilization {stats.utilization:.1%} "
        f"(peak slots {stats.peak_blocks_used * block_size} vs {contiguous_slots} "
        f"for the contiguous static-batch cache)"
    )


def test_out_of_blocks_raises(our_model, test_prompts):
    pool, bm = make_cache(our_model, num_blocks=2, block_size=16)
    with pytest.raises(OutOfBlocks):
        paged_generate_batch(our_model, [test_prompts[-1]], 4, pool, bm)  # 100-token prompt
