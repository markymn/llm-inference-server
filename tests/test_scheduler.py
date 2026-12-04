"""Scheduler tests with a fake model: fast, so they can hammer the bookkeeping."""

import random

import pytest

from minillm.kv.block_manager import BlockManager
from minillm.scheduler import Scheduler, SchedulerConfig
from minillm.sequence import SamplingParams, Sequence, Status


def fake_run(sched: Scheduler, step) -> list[Sequence]:
    """Pretend to run the model: cache the fed tokens, emit token 7 for every sequence
    whose prompt is now complete. Return finished."""
    done = []
    for s, n in zip(step.seqs, step.num_feed, strict=True):
        assert len(s.block_table) * sched.blocks.block_size >= s.num_tokens
        assert 1 <= n <= s.num_tokens - s.num_cached
        s.num_cached += n
        if s.num_cached < s.num_tokens:
            continue  # part-way through a chunked prompt
        s.output_ids.append(7)
        if len(s.output_ids) >= s.params.max_tokens:
            sched.finish(s, "length")
            done.append(s)
    return done


def check_invariants(sched: Scheduler) -> None:
    held = sum(len(s.block_table) for s in sched.running)
    assert sched.blocks.num_used == held, "blocks owned by nobody (leak) or double-owned"
    for s in sched.waiting:
        assert s.block_table == [] and s.status in (Status.WAITING, Status.PREEMPTED)
    for s in sched.running:
        assert s.status is Status.RUNNING


def seq(prompt_len: int, max_tokens: int) -> Sequence:
    return Sequence([1] * prompt_len, SamplingParams(max_tokens=max_tokens))


def test_prefill_priority_then_decode():
    sched = Scheduler(BlockManager(16, 4), SchedulerConfig(watermark=0))
    a, b = seq(5, 3), seq(3, 3)
    sched.add(a)
    sched.add(b)
    step, _ = sched.schedule()
    assert step.is_prefill and step.seqs == [a, b]
    fake_run(sched, step)
    sched.add(c := seq(2, 3))
    step, _ = sched.schedule()  # c is waiting: prefill it before decoding a, b again
    assert step.is_prefill and step.seqs == [c]
    fake_run(sched, step)
    step, _ = sched.schedule()
    assert not step.is_prefill and step.seqs == [a, b, c]
    # Regression: the step's list must not alias scheduler.running, which finish() mutates
    # while the engine is still iterating over the step.
    assert step.seqs is not sched.running
    sched.finish(a, "stop")
    assert step.seqs == [a, b, c]


def test_preempts_most_recent_and_requeues_at_front():
    # 3 blocks of 4 slots. a: 4 tokens, b: 4 tokens -> 2 blocks; c waits on the 3rd.
    sched = Scheduler(BlockManager(3, 4), SchedulerConfig(watermark=0))
    a, b = seq(4, 10), seq(4, 10)
    for s in (a, b):
        sched.add(s)
    fake_run(sched, sched.schedule()[0])  # prefill a, b; each now has 5 tokens
    step, _ = sched.schedule()  # decode: a grows into block 3, b can't grow -> b preempted
    assert step.seqs == [a]
    assert b.status is Status.PREEMPTED and b.num_cached == 0 and b.block_table == []
    assert list(sched.waiting) == [b] and sched.num_preemptions == 1
    check_invariants(sched)


def test_request_larger_than_pool_is_rejected_not_stuck():
    sched = Scheduler(BlockManager(2, 4), SchedulerConfig(watermark=0))
    big, small = seq(9, 1), seq(2, 1)
    sched.add(big)
    sched.add(small)
    step, rejected = sched.schedule()
    assert rejected == [big] and big.finish_reason == "length"
    assert step.seqs == [small]


def test_lone_sequence_outgrowing_pool_finishes_with_length():
    sched = Scheduler(BlockManager(2, 4), SchedulerConfig(watermark=0))
    s = seq(4, 100)
    sched.add(s)
    while sched.has_work():
        step, _ = sched.schedule()
        if step:
            fake_run(sched, step)
    # All 8 slots filled; the token sampled from position 8 needs no slot, so it is emitted.
    assert s.finish_reason == "length" and s.num_tokens == 9 and len(s.output_ids) == 5
    assert sched.blocks.num_free == 2


@pytest.mark.parametrize("chunked", [False, True])
def test_randomized_arrivals_aborts_and_preemption_never_leak(chunked):
    rng = random.Random(0)
    bm = BlockManager(num_blocks=48, block_size=4)
    cfg = SchedulerConfig(
        max_num_seqs=16, max_prefill_tokens=64, chunked_prefill=chunked, max_num_batched_tokens=24
    )
    sched = Scheduler(bm, cfg)
    pending = [seq(rng.randint(1, 40), rng.randint(1, 30)) for _ in range(1500)]
    all_seqs = list(pending)
    aborted = set()
    while pending or sched.has_work():
        for _ in range(rng.choice([0, 0, 1, 2, 4])):
            if pending:
                sched.add(pending.pop())
        if rng.random() < 0.05:  # cancel a random unfinished request
            live = list(sched.waiting) + sched.running
            if live:
                victim = rng.choice(live)
                sched.finish(victim, "abort")
                aborted.add(victim.request_id)
        step, _ = sched.schedule()
        if step:
            assert len(set(map(id, step.seqs))) == len(step.seqs)
            if chunked:
                assert sum(step.num_feed) <= max(24, len(step.seqs))
            fake_run(sched, step)
        check_invariants(sched)

    assert bm.num_free == bm.num_blocks and all(c == 0 for c in bm.ref_counts)
    assert sched.num_preemptions > 0, "test should exercise preemption"
    for s in all_seqs:
        assert s.is_finished
        if s.request_id in aborted:
            continue
        # Max request is 70 tokens vs a 192-slot pool, so every request completes in full.
        assert s.finish_reason == "length" and len(s.output_ids) == s.params.max_tokens


def test_chunked_prefill_decodes_first_and_splits_prompts_by_budget():
    cfg = SchedulerConfig(watermark=0, chunked_prefill=True, max_num_batched_tokens=8)
    sched = Scheduler(BlockManager(32, 4), cfg)
    a = seq(3, 5)
    sched.add(a)
    step, _ = sched.schedule()
    assert step.seqs == [a] and step.num_feed == [3] and step.is_prefill
    fake_run(sched, step)  # a now decodes
    sched.add(b := seq(20, 2))
    sched.add(c := seq(2, 2))
    step, _ = sched.schedule()  # a's decode, then 7 of b's 20 prompt tokens; c waits
    assert step.seqs == [a, b] and step.num_feed == [1, 7]
    assert len(b.block_table) == 5  # blocks for the whole prompt are taken at admission
    fake_run(sched, step)
    assert b.output_ids == []  # nothing sampled mid-prompt
    step, _ = sched.schedule()  # a decodes, b continues (7), c gets nothing: budget spent
    assert step.seqs == [a, b] and step.num_feed == [1, 7]
    fake_run(sched, step)
    step, _ = sched.schedule()  # b finishes its prompt (6), c is admitted with the rest (1)
    assert step.seqs == [a, b, c] and step.num_feed == [1, 6, 1]
    fake_run(sched, step)
    assert b.output_ids == [7] and c.output_ids == []
