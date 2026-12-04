"""Where does a decode step's time go? Times one engine decode step and its parts.

python bench/profile_decode.py --batch 32 --context 400
"""

from __future__ import annotations

import argparse
import sys
import time
from collections.abc import Callable
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from minillm.attention.paged import PagedBatch, PagedKVBackend  # noqa: E402
from minillm.config import DEFAULT_MODEL, pick_device, synchronize  # noqa: E402
from minillm.engine import Engine  # noqa: E402
from minillm.sequence import SamplingParams  # noqa: E402


class _NoAttention:
    def attend(self, layer, q, k, v):
        return q


def time_ms(fn: Callable[[], object], device: torch.device, n: int = 10) -> float:
    fn()
    synchronize(device)
    t = time.perf_counter()
    for _ in range(n):
        fn()
    synchronize(device)
    return (time.perf_counter() - t) / n * 1000


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--context", type=int, default=400)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--dtype", default="bfloat16")
    args = ap.parse_args()

    device = pick_device(args.device)
    eng = Engine.from_pretrained(DEFAULT_MODEL, device, args.dtype, kv_cache_gb=1)
    for i in range(args.batch):
        prompt = [1000 + (i * 7 + j) % 5000 for j in range(args.context)]
        eng.add_request(prompt, SamplingParams(max_tokens=100_000, ignore_eos=True))
    while eng.scheduler.waiting:
        eng.step()  # prefill everyone
    for _ in range(3):
        eng.step()  # warm up decode

    seqs = list(eng.scheduler.running)
    for s in seqs:
        eng.blocks.grow(s.block_table, s.num_tokens)
    bs = eng.blocks.block_size
    tables, ctx = [s.block_table for s in seqs], [s.num_cached for s in seqs]
    batch = PagedBatch.build(tables, ctx, [1] * len(seqs), bs, device)
    ids = torch.ones((len(seqs), 1), dtype=torch.long, device=device)
    pos = torch.tensor([[c] for c in ctx], device=device)

    with torch.inference_mode():
        rows = {
            "full engine decode step": time_ms(eng.step, device),
            "  PagedBatch.build": time_ms(
                lambda: PagedBatch.build(tables, ctx, [1] * len(seqs), bs, device), device
            ),
            "  model forward, paged attention": time_ms(
                lambda: eng.model(ids, pos, PagedKVBackend(eng.pool, batch)), device
            ),
            "  model forward, attention skipped": time_ms(
                lambda: eng.model(ids, pos, _NoAttention()), device
            ),
        }
    print(f"device={device} dtype={args.dtype} batch={args.batch} context~{args.context}")
    for k, v in rows.items():
        print(f"{k:40s} {v:7.1f} ms")


if __name__ == "__main__":
    main()
