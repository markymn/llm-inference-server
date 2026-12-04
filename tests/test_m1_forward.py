"""M1: our Qwen2 forward pass matches Hugging Face, logits and greedy tokens."""

import pytest
import torch
from model_fixtures import hf_greedy

from minillm.generate import greedy_generate
from minillm.kv.contiguous import ContiguousKVCache

pytestmark = pytest.mark.model

MAX_NEW = 32


def test_prefill_logits_match_hf(our_model, hf_model, test_prompts):
    worst = 0.0
    for prompt in test_prompts:
        ids = torch.tensor([prompt])
        with torch.inference_mode():
            ref = hf_model(ids).logits.float()
            cache = ContiguousKVCache(our_model.cfg, 1, len(prompt), ids.device, torch.float32)
            cache.begin_step(torch.ones_like(ids, dtype=torch.bool))
            ours = our_model.logits(our_model(ids, torch.arange(len(prompt))[None], cache))
        worst = max(worst, (ours - ref).abs().max().item())
    assert worst < 1e-3, f"max abs logit diff {worst}"


def test_greedy_tokens_match_hf(our_model, hf_model, test_prompts):
    assert len(test_prompts) >= 20
    for prompt in test_prompts:
        expected = hf_greedy(hf_model, prompt, MAX_NEW)
        # HF stops on EOS too (generation_config eos ids); use the same stop set.
        got = greedy_generate(our_model, prompt, MAX_NEW, our_model.cfg.eos_token_ids)
        assert got == expected, f"prompt {prompt[:8]}...: {got} != {expected}"
