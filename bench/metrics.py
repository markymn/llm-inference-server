"""Latency/throughput metrics shared by every benchmark script.

Definitions (used identically for the HF baseline and our engine):
  TTFT  = time of first output token - request arrival time
  TPOT  = (time of last token - time of first token) / (output tokens - 1)
  throughput = total output tokens / wall time from first arrival to last token
"""

from __future__ import annotations

import math
import statistics
from dataclasses import dataclass, field


@dataclass
class RequestTiming:
    arrival: float
    token_times: list[float] = field(default_factory=list)

    @property
    def ttft(self) -> float:
        return self.token_times[0] - self.arrival

    @property
    def tpot(self) -> float | None:
        n = len(self.token_times)
        if n < 2:
            return None
        return (self.token_times[-1] - self.token_times[0]) / (n - 1)


def percentile(xs: list[float], p: float) -> float:
    """Nearest-rank percentile (no interpolation), p in [0, 100]."""
    s = sorted(xs)
    k = max(0, min(len(s) - 1, math.ceil(p / 100 * len(s)) - 1))
    return s[k]


def summarize(timings: list[RequestTiming], t_start: float) -> dict:
    t_end = max(t.token_times[-1] for t in timings)
    wall = t_end - t_start
    out_tokens = sum(len(t.token_times) for t in timings)
    ttfts = [t.ttft for t in timings]
    tpots = [x for t in timings if (x := t.tpot) is not None]
    return {
        "requests": len(timings),
        "output_tokens": out_tokens,
        "wall_s": wall,
        "output_tok_per_s": out_tokens / wall,
        "req_per_s": len(timings) / wall,
        "ttft_p50_ms": 1000 * percentile(ttfts, 50),
        "ttft_p99_ms": 1000 * percentile(ttfts, 99),
        "tpot_p50_ms": 1000 * percentile(tpots, 50) if tpots else float("nan"),
        "tpot_p99_ms": 1000 * percentile(tpots, 99) if tpots else float("nan"),
        "ttft_mean_ms": 1000 * statistics.fmean(ttfts),
        # Raw per-request values, so any percentile can be recomputed later.
        "raw_ttft_s": ttfts,
        "raw_tpot_s": tpots,
    }
