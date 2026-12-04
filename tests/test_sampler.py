import torch

from minillm.sampler import sample, sampling_probs
from minillm.sequence import SamplingParams


def gen(seed: int) -> torch.Generator:
    g = torch.Generator()
    g.manual_seed(seed)
    return g


def test_greedy_is_argmax():
    logits = torch.randn(4, 50, generator=gen(0))
    assert sample(logits, [SamplingParams()] * 4, [None] * 4) == logits.argmax(-1).tolist()


def test_top_k_1_and_tiny_top_p_are_greedy():
    logits = torch.randn(3, 50, generator=gen(1))
    for p in (
        SamplingParams(temperature=1.0, top_k=1),
        SamplingParams(temperature=1.0, top_p=1e-6),
    ):
        assert sample(logits, [p] * 3, [gen(i) for i in range(3)]) == logits.argmax(-1).tolist()


def test_top_k_keeps_exactly_k():
    logits = torch.arange(10, dtype=torch.float32)
    probs = sampling_probs(logits, SamplingParams(temperature=1.0, top_k=3))
    assert torch.allclose(probs.sum(), torch.tensor(1.0))
    assert set(torch.nonzero(probs).flatten().tolist()) == {7, 8, 9}


def test_top_p_keeps_smallest_nucleus():
    probs_in = torch.tensor([0.5, 0.3, 0.15, 0.05])
    probs = sampling_probs(probs_in.log(), SamplingParams(temperature=1.0, top_p=0.8))
    assert set(torch.nonzero(probs).flatten().tolist()) == {0, 1}  # 0.5 + 0.3 >= 0.8
    assert torch.allclose(probs, torch.tensor([0.625, 0.375, 0.0, 0.0]))


def test_seeded_sampling_is_reproducible_and_varies():
    logits = torch.zeros(1, 1000)
    p = SamplingParams(temperature=1.0)
    g = gen(5)
    b = [sample(logits, [p], [g])[0] for _ in range(20)]
    g2 = gen(5)
    c = [sample(logits, [p], [g2])[0] for _ in range(20)]
    assert b == c and len(set(b)) > 1
