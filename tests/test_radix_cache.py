import random
from collections import Counter

import pytest

from minillm.kv.block_manager import BlockManager
from minillm.kv.radix_cache import RadixCache
from minillm.scheduler import Scheduler, SchedulerConfig
from minillm.sequence import SamplingParams, Sequence, Status

BS = 4


def setup(num_blocks=32):
    bm = BlockManager(num_blocks, BS)
    return bm, RadixCache(bm)


def owned(bm, n):
    """Allocate n blocks as a sequence would (ref 1, owned by the 'sequence')."""
    return [bm.allocate() for _ in range(n)]


def donate(bm, cache, tokens, blocks):
    """What the scheduler does on release: insert, then drop the sequence's refs."""
    cache.insert(tokens, blocks)
    for b in blocks:
        bm.decref(b)


def tree_blocks(cache):
    return [b for n in cache._nodes() for b in n.blocks]


def test_insert_then_match_whole_chunks_only():
    bm, cache = setup()
    toks = list(range(12))
    blocks = owned(bm, 3)
    donate(bm, cache, toks, blocks)
    assert cache.match(toks) == blocks
    assert cache.match(toks + [99, 98]) == blocks  # extra partial chunk ignored
    assert cache.match(toks[:7]) == blocks[:1]  # only 1 full chunk of the query
    assert cache.match([1, 2, 3, 4]) == []  # differs in the first chunk
    assert cache.match(toks[:4] + [0, 0, 0, 0]) == blocks[:1]  # diverges in chunk 2
    assert all(bm.ref_counts[b] == 1 for b in blocks)  # held by the cache only


def test_split_on_divergence_and_shared_prefix_is_stored_once():
    bm, cache = setup()
    a = list(range(12))
    b = list(range(8)) + [50, 51, 52, 53]
    blocks_a = owned(bm, 3)
    donate(bm, cache, a, blocks_a)
    blocks_b = owned(bm, 3)  # b recomputed its prefix into its own blocks
    donate(bm, cache, b, blocks_b)
    # The first 2 chunks keep a's blocks; b's duplicates were freed.
    assert cache.match(b) == blocks_a[:2] + [blocks_b[2]]
    assert bm.ref_counts[blocks_b[0]] == 0 and bm.ref_counts[blocks_b[1]] == 0
    # Tree shape: root -> [c0, c1] -> {[a2], [b2]}
    (mid,) = cache.root.children.values()
    assert len(mid.key) == 2 and len(mid.children) == 2
    assert cache.num_cached_blocks == 4 == len(tree_blocks(cache))


def test_insert_of_matched_blocks_is_idempotent():
    bm, cache = setup()
    toks = list(range(8))
    donate(bm, cache, toks, owned(bm, 2))
    blocks = cache.match(toks)
    for b in blocks:
        bm.incref(b)  # a sequence reuses them
    donate(bm, cache, toks, blocks)  # ...and releases them again
    assert all(bm.ref_counts[b] == 1 for b in blocks) and cache.num_cached_blocks == 2


def test_evict_lru_leaf_first_and_cascade_to_parent():
    bm, cache = setup()
    base = list(range(4))
    donate(bm, cache, base + [10] * 4, owned(bm, 2))  # older branch
    donate(bm, cache, base + [20] * 4, owned(bm, 2))  # newer branch (shares chunk 0)
    cache.match(base + [20] * 4)  # touch the newer one again
    used = bm.num_used
    assert cache.evict(1) == 1  # evicts the [10]*4 leaf (least recently used)
    assert bm.num_used == used - 1
    assert cache.match(base + [10] * 4) == cache.match(base)  # only the shared chunk left
    assert cache.match(base + [20] * 4) != cache.match(base)  # newer branch survived
    assert cache.evict_all() == 2  # [20] leaf, then the now-childless shared parent
    assert bm.num_free == bm.num_blocks and cache.num_cached_blocks == 0


def test_blocks_in_use_are_never_evicted():
    bm, cache = setup()
    toks = list(range(8))
    donate(bm, cache, toks, owned(bm, 2))
    pinned = cache.match(toks)
    for b in pinned:
        bm.incref(b)
    assert cache.evict(10) == 0
    assert cache.match(toks) == pinned
    for b in pinned:
        bm.decref(b)
    assert cache.evict(10) == 2


# --- scheduler with the cache, fake model -------------------------------------------------


def check_refcounts(sched: Scheduler) -> None:
    """Every block's ref count == number of running sequences using it + 1 if cached."""
    expected = Counter(b for s in sched.running for b in s.block_table)
    expected.update(tree_blocks(sched.cache))
    for b in range(sched.blocks.num_blocks):
        assert sched.blocks.ref_counts[b] == expected.get(b, 0), f"block {b}"


@pytest.mark.parametrize("chunked", [False, True])
def test_randomized_scheduler_with_cache_has_exact_refcounts(chunked):
    rng = random.Random(1)
    bm = BlockManager(40, BS)
    cache = RadixCache(bm)
    cfg = SchedulerConfig(
        max_num_seqs=12, max_prefill_tokens=64, chunked_prefill=chunked, max_num_batched_tokens=18
    )
    sched = Scheduler(bm, cfg, cache)
    prefixes = [[rng.randrange(5) for _ in range(rng.randint(0, 20))] for _ in range(6)]
    pending = [
        Sequence(
            rng.choice(prefixes) + [rng.randrange(5) for _ in range(rng.randint(1, 12))],
            SamplingParams(max_tokens=rng.randint(1, 15)),
        )
        for _ in range(1500)
    ]
    while pending or sched.has_work():
        for _ in range(rng.choice([0, 1, 2, 3])):
            if pending:
                sched.add(pending.pop())
        if rng.random() < 0.05 and sched.running:
            sched.finish(rng.choice(sched.running), "abort")
        step, _ = sched.schedule()
        if step:
            for s, n in zip(step.seqs, step.num_feed, strict=True):
                s.num_cached += n
            if step.is_prefill:
                sched.cache_computed(step.seqs)
            for s in step.seqs:
                if s.num_cached < s.num_tokens:
                    continue  # mid-prompt (chunked): nothing sampled yet
                s.output_ids.append(rng.randrange(5))
                if len(s.output_ids) >= s.params.max_tokens:
                    sched.finish(s, "length")
        check_refcounts(sched)
        for s in sched.running:
            assert s.status is Status.RUNNING
    assert sched.prefix_hit_rate > 0.2
    assert sched.num_preemptions > 0
    cache.evict_all()
    assert bm.num_free == bm.num_blocks


def test_burst_shares_prefix_while_first_requests_still_run():
    """Regression: prefixes must be shareable right after prefill, not only on finish."""
    bm = BlockManager(64, BS)
    cache = RadixCache(bm)
    sched = Scheduler(bm, SchedulerConfig(max_prefill_tokens=12, watermark=0), cache)
    shared = list(range(8))  # 2 full blocks
    seqs = [Sequence(shared + [100 + i], SamplingParams(max_tokens=50)) for i in range(3)]
    for s in seqs:
        sched.add(s)
    step, _ = sched.schedule()  # budget 12 tokens: only the first 9-token prompt fits
    assert step.is_prefill and step.seqs == [seqs[0]]
    seqs[0].num_cached = seqs[0].num_tokens
    sched.cache_computed(step.seqs)
    step, _ = sched.schedule()  # the others now hit the 8 cached tokens: 1 new token each
    assert step.is_prefill and step.seqs == seqs[1:]
    assert all(s.num_cached == 8 for s in seqs[1:]) and seqs[0].status is Status.RUNNING
    assert seqs[1].block_table[:2] == seqs[0].block_table[:2]
    check_refcounts(sched)
