"""Shared fixtures for tests that need the real model (loaded once per session, CPU fp32)."""

from __future__ import annotations

import random

import pytest
import torch

from minillm.config import resolve_model_dir

# Mix of natural prompts (chat-templated and raw) and random-token prompts.
NATURAL_PROMPTS = [
    "The capital of France is",
    "def fibonacci(n):",
    "Explain why the sky is blue in one sentence.",
    "List three prime numbers:",
    "Once upon a time, in a small village by the sea,",
    "Translate to German: The cat sleeps on the warm windowsill.",
    "1, 1, 2, 3, 5, 8,",
    "Q: What is 17 * 23?\nA:",
    "The most important idea in operating systems is",
    "Write a haiku about memory paging.",
    "import torch\nimport torch.nn as nn\n\nclass",
    "Summarize: Large language models generate text one token at a time.",
]


@pytest.fixture(scope="session")
def model_dir():
    return resolve_model_dir()


@pytest.fixture(scope="session")
def tokenizer(model_dir):
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(model_dir)


@pytest.fixture(scope="session")
def our_model(model_dir):
    from minillm.model.loader import load_model

    torch.manual_seed(0)
    return load_model(model_dir, torch.device("cpu"), torch.float32)


@pytest.fixture(scope="session")
def hf_model(model_dir):
    from transformers import AutoModelForCausalLM

    return AutoModelForCausalLM.from_pretrained(model_dir, dtype=torch.float32).eval()


@pytest.fixture(scope="session")
def test_prompts(tokenizer) -> list[list[int]]:
    """24 prompts: raw text, chat-templated text, and random token sequences."""
    prompts = [tokenizer.encode(p) for p in NATURAL_PROMPTS]
    for p in NATURAL_PROMPTS[:6]:
        msgs = [{"role": "user", "content": p}]
        text = tokenizer.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)
        prompts.append(tokenizer.encode(text))
    rng = random.Random(0)
    for n in (1, 5, 16, 17, 33, 100):  # include block-size multiples and off-by-ones
        prompts.append([rng.randrange(1000, 100000) for _ in range(n)])
    return [list(p) for p in prompts]


def hf_greedy(hf_model, prompt: list[int], max_new_tokens: int) -> list[int]:
    with torch.inference_mode():
        out = hf_model.generate(
            torch.tensor([prompt]),
            attention_mask=torch.ones(1, len(prompt), dtype=torch.long),
            max_new_tokens=max_new_tokens,
            do_sample=False,
            repetition_penalty=1.0,
            temperature=None,
            top_p=None,
            top_k=None,
            pad_token_id=151643,
        )
    return out[0, len(prompt) :].tolist()
