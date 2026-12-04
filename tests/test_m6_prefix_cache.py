"""M6: prefix caching changes nothing about outputs, only how much prefill is done."""

import random

import pytest

from minillm.engine import Engine
from minillm.scheduler import SchedulerConfig
from minillm.sequence import SamplingParams

pytestmark = pytest.mark.model

SYSTEM = (
    "You are a meticulous assistant for a systems engineering team. Always answer "
    "concisely, prefer concrete numbers, cite the relevant subsystem (scheduler, KV "
    "cache, memory allocator, network stack, storage engine), and flag any assumption "
    "you make. If a question is ambiguous, state the most likely interpretation first."
)
QUESTIONS = [
    "Why does paging reduce memory fragmentation?",
    "What is a block table?",
    "How does continuous batching work?",
    "What does preemption cost?",
    "Define time to first token.",
    "Why is decode memory-bound?",
    "What is a radix tree?",
    "When should a cache evict entries?",
    "Explain copy-on-write.",
    "What is head-of-line blocking?",
]


def build_requests(tokenizer, rng):
    def chat(msgs):
        text = tokenizer.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)
        return tokenizer.encode(text)

    sys_msg = {"role": "system", "content": SYSTEM}
    reqs = []
    for q in QUESTIONS * 3:  # single turn; repeated questions are full-prefix hits
        reqs.append(chat([sys_msg, {"role": "user", "content": q}]))
    for q1, q2 in zip(QUESTIONS, reversed(QUESTIONS), strict=True):  # two-turn chats
        reqs.append(
            chat(
                [
                    sys_msg,
                    {"role": "user", "content": q1},
                    {"role": "assistant", "content": "Short answer: it depends on load."},
                    {"role": "user", "content": q2},
                ]
            )
        )
    rng.shuffle(reqs)
    return reqs


def run(engine, reqs, rng):
    pending, seqs = list(reqs), []
    while pending or engine.has_work():
        for _ in range(rng.choice([0, 1, 2])):
            if pending:
                seqs.append(engine.add_request(pending.pop(), SamplingParams(max_tokens=12)))
        engine.step()
    return seqs


def test_outputs_identical_with_and_without_prefix_cache(our_model, tokenizer):
    reqs = build_requests(tokenizer, random.Random(0))
    results = {}
    for enabled in (False, True):
        # 40 blocks x 16 = 640 slots vs ~100-token prompts: forces eviction + preemption.
        engine = Engine(
            our_model,
            num_blocks=40,
            block_size=16,
            sched_cfg=SchedulerConfig(max_num_seqs=6),
            enable_prefix_cache=enabled,
        )
        seqs = run(engine, reqs, random.Random(1))
        results[enabled] = (seqs, engine)
        print(f"\nprefix_cache={enabled}: {engine.stats_line()}, stats={engine.stats}")

    off, on = results[False][0], results[True][0]
    on_by_prompt = {tuple(s.prompt_ids): s.output_ids for s in on}
    for s in off:
        assert on_by_prompt[tuple(s.prompt_ids)] == s.output_ids

    engine_on = results[True][1]
    assert engine_on.scheduler.prefix_hit_rate > 0.5
    assert engine_on.cache.num_evicted_blocks > 0, "pool should be small enough to evict"
    assert engine_on.stats.prefill_tokens < results[False][1].stats.prefill_tokens
    # Everything not cached is free; after dropping the cache, the pool is fully free.
    assert engine_on.blocks.num_used == engine_on.cache.num_cached_blocks
    engine_on.cache.evict_all()
    assert engine_on.blocks.num_free == engine_on.blocks.num_blocks
