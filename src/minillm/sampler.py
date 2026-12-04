"""Turn last-position logits into next tokens: greedy, temperature, top-k, top-p."""

from __future__ import annotations

import torch

from minillm.sequence import SamplingParams


def sample(
    logits: torch.Tensor, params: list[SamplingParams], generators: list[torch.Generator | None]
) -> list[int]:
    """logits: [B, V] fp32. One token per row, each row with its own params."""
    greedy = logits.argmax(-1).tolist()
    out: list[int] = []
    for i, p in enumerate(params):
        if p.temperature <= 0:
            out.append(greedy[i])
            continue
        probs = sampling_probs(logits[i], p)
        tok = torch.multinomial(probs.cpu(), 1, generator=generators[i])
        out.append(int(tok))
    return out


def sampling_probs(logits: torch.Tensor, p: SamplingParams) -> torch.Tensor:
    """Probability vector after temperature, top-k and top-p (nucleus) filtering."""
    logits = logits / p.temperature
    if p.top_k > 0:
        kth = torch.topk(logits, min(p.top_k, logits.shape[-1])).values[-1]
        logits = logits.masked_fill(logits < kth, float("-inf"))
    probs = torch.softmax(logits, -1)
    if p.top_p < 1.0:
        sorted_probs, idx = probs.sort(descending=True)
        # Keep the smallest prefix whose mass reaches top_p (always keep the top token).
        drop = sorted_probs.cumsum(-1) - sorted_probs >= p.top_p
        sorted_probs[drop] = 0.0
        probs = torch.zeros_like(probs).scatter(-1, idx, sorted_probs)
        probs = probs / probs.sum()
    return probs
