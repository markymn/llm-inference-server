"""Plain attention math shared by every KV backend."""

from __future__ import annotations

import torch
import torch.nn.functional as F


def gqa_attention(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, mask: torch.Tensor
) -> torch.Tensor:
    """Grouped-query attention.

    q: [B, H, T, D]; k, v: [B, KVH, S, D]; mask: bool, broadcastable to [B, 1, T, S],
    True = may attend. Each KV head serves H // KVH consecutive query heads.

    enable_gqa lets SDPA broadcast the KV heads instead of materializing H // KVH copies
    with repeat_interleave (that copy cost more than the attention itself: see RESULTS.md).
    """
    return F.scaled_dot_product_attention(q, k, v, attn_mask=mask, enable_gqa=True)
