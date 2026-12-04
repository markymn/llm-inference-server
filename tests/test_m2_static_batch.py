"""M2: static batching (left padding + masks) gives the same greedy output as one-at-a-time."""

import pytest

from minillm.generate import greedy_generate, greedy_generate_batch

pytestmark = pytest.mark.model

MAX_NEW = 24


@pytest.fixture(scope="module")
def single_outputs(our_model, test_prompts):
    stop = our_model.cfg.eos_token_ids
    return [greedy_generate(our_model, p, MAX_NEW, stop) for p in test_prompts]


@pytest.mark.parametrize("batch_size", [24, 5])
def test_batched_equals_single(our_model, test_prompts, single_outputs, batch_size):
    stop = our_model.cfg.eos_token_ids
    got: list[list[int]] = []
    for i in range(0, len(test_prompts), batch_size):
        got += greedy_generate_batch(
            our_model, test_prompts[i : i + batch_size], MAX_NEW, stop, pad_id=151643
        )
    for i, (g, s) in enumerate(zip(got, single_outputs, strict=True)):
        assert g == s, f"prompt {i} (len {len(test_prompts[i])}): batched {g} != single {s}"
