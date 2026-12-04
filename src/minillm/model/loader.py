"""Load Qwen2 weights from safetensors into our own module tree."""

from __future__ import annotations

from pathlib import Path

import torch
from safetensors.torch import load_file

from minillm.config import ModelConfig
from minillm.model.qwen2 import Qwen2ForCausalLM, RotaryEmbedding


def load_model(model_dir: str | Path, device: torch.device, dtype: torch.dtype) -> Qwen2ForCausalLM:
    model_dir = Path(model_dir)
    cfg = ModelConfig.from_dir(model_dir)
    state: dict[str, torch.Tensor] = {}
    for f in sorted(model_dir.glob("*.safetensors")):
        state.update(load_file(str(f)))

    # Build on the meta device (no memory, no random init), then adopt the real tensors.
    with torch.device("meta"):
        model = Qwen2ForCausalLM(cfg)
    missing, unexpected = model.load_state_dict(state, strict=False, assign=True)
    allowed_missing = {"lm_head.weight"} if cfg.tie_word_embeddings else set()
    if set(missing) - allowed_missing or unexpected:
        raise ValueError(f"checkpoint mismatch: missing={missing} unexpected={unexpected}")
    if cfg.tie_word_embeddings:
        # assign=True replaced embed_tokens.weight with a new Parameter; re-tie the head.
        model.lm_head.weight = model.model.embed_tokens.weight

    # RoPE frequencies are derived, not stored in the checkpoint, so the meta-device module
    # has no data for them. Build them after the dtype cast so they stay fp32 even when the
    # weights are bf16/fp16 (low-precision frequencies visibly shift long-range positions).
    model.rotary = RotaryEmbedding(cfg.head_dim, cfg.rope_theta)
    model = model.to(device=device, dtype=dtype)
    model.rotary = RotaryEmbedding(cfg.head_dim, cfg.rope_theta).to(device)
    return model.eval()
