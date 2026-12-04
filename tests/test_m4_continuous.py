"""M4: continuous batching with random arrivals, preemption and aborts gives the same greedy
outputs as running each request alone, and leaks no KV blocks."""

import random

import pytest

from minillm.engine import Engine
from minillm.generate import greedy_generate
from minillm.scheduler import SchedulerConfig
from minillm.sequence import SamplingParams

pytestmark = pytest.mark.model

N_REQUESTS = 220


@pytest.mark.parametrize(
    "prefix_cache,chunked", [(False, False), (True, False), (False, True), (True, True)]
)
def test_randomized_continuous_batching_matches_single(
    our_model, test_prompts, prefix_cache, chunked
):
    rng = random.Random(0)
    reqs = []
    for i in range(N_REQUESTS):
        if i % 4 == 0:  # some natural prompts (these tend to stop on EOS early)
            prompt = rng.choice(test_prompts)
        else:
            prompt = [rng.randrange(1000, 100000) for _ in range(rng.randint(1, 64))]
        reqs.append((prompt, rng.randint(1, 20)))

    # 48 blocks x 16 = 768 token slots, far less than the offered load: forces preemption.
    # Chunked prefill admits more slowly (40 prompt tokens a step), so it gets fewer.
    engine = Engine(
        our_model,
        num_blocks=24 if chunked else 48,
        block_size=16,
        # M8: a 40-token budget splits most prompts across steps, at chunk boundaries
        # that don't line up with KV blocks.
        sched_cfg=SchedulerConfig(
            max_num_seqs=24,
            max_prefill_tokens=512,
            chunked_prefill=chunked,
            max_num_batched_tokens=40,
        ),
        enable_prefix_cache=prefix_cache,  # M6: also covers preempted seqs resuming from cache
    )
    pending = list(reversed(reqs))
    seqs = []
    aborted = set()
    while pending or engine.has_work():
        # Requests arrive between steps, 0-3 at a time.
        for _ in range(rng.choice([0, 0, 1, 1, 2, 3])):
            if pending:
                prompt, max_tokens = pending.pop()
                seqs.append(engine.add_request(prompt, SamplingParams(max_tokens=max_tokens)))
        if seqs and rng.random() < 0.02:
            victim = rng.choice(seqs)
            if not victim.is_finished:
                engine.abort(victim.request_id)
                aborted.add(victim.request_id)
        engine.step()

    if engine.cache is not None:
        assert engine.blocks.num_used == engine.cache.num_cached_blocks
        engine.cache.evict_all()
    assert engine.blocks.num_free == engine.blocks.num_blocks, "KV blocks leaked"
    assert all(c == 0 for c in engine.blocks.ref_counts)
    assert engine.scheduler.num_preemptions > 0, "pool should be small enough to preempt"
    assert len(aborted) > 0

    stop = our_model.cfg.eos_token_ids
    checked = 0
    for s in seqs:
        assert s.is_finished
        if s.request_id in aborted:
            continue
        expected = greedy_generate(our_model, s.prompt_ids, s.params.max_tokens, stop)
        assert s.output_ids == expected, f"{s.request_id} (preempted {s.num_preemptions}x)"
        checked += 1
    assert checked >= 200
    print(
        f"\nchecked {checked} requests, {len(aborted)} aborted, "
        f"{engine.scheduler.num_preemptions} preemptions, {engine.stats_line()}, "
        f"stats={engine.stats}"
    )
