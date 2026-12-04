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
    """
    n_rep = q.shape[1] // k.shape[1]
    if n_rep > 1:
        k = k.repeat_interleave(n_rep, dim=1)
        v = v.repeat_interleave(n_rep, dim=1)
    return F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
