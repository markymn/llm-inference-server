"""Render benchmark JSONL results as Markdown tables (for RESULTS.md).

Every value is the median across runs of that run's value (throughput, each latency
percentile, utilization, hit rate). Rows are grouped by (workload, arrival rate).
Usage: python bench/report.py bench/results/m7_mps.jsonl [more.jsonl ...]
"""

from __future__ import annotations

import json
import statistics
import sys
from collections import defaultdict

COLS = [
    ("output_tok_per_s", "out tok/s", "{:.1f}"),
    ("req_per_s", "req/s", "{:.2f}"),
    ("ttft_p50_ms", "TTFT p50 ms", "{:.0f}"),
    ("ttft_p99_ms", "TTFT p99 ms", "{:.0f}"),
    ("tpot_p50_ms", "TPOT p50 ms", "{:.1f}"),
    ("tpot_p99_ms", "TPOT p99 ms", "{:.1f}"),
    ("kv_active_util_mean", "KV util mean", "{:.1%}"),
    ("prefix_hit_rate", "prefix hit", "{:.1%}"),
]


def _median(runs: list[dict], key: str) -> float | None:
    vals = [r[key] for r in runs if r.get(key) is not None]
    return statistics.median(vals) if vals else None


def engine_label(r: dict) -> str:
    s = r["settings"]
    if r["engine"].startswith("hf-"):
        if s.get("mode") == "sequential":
            return "HF sequential"
        return f"HF static bs={s['batch_size']}"
    return r["engine"]


def main(paths: list[str]) -> None:
    rows = []
    for p in paths:
        with open(p) as f:
            rows += [json.loads(line) for line in f if line.strip()]
    groups: dict[tuple, list[dict]] = defaultdict(list)
    for r in rows:
        s = r["settings"]
        groups[(s.get("workload", "mixed"), s.get("rate", 0.0), s["num_requests"])].append(r)

    for (workload, rate, n), rs in groups.items():
        arrivals = "all at t=0 (offline)" if not rate else f"Poisson {rate:g} req/s"
        print(f"\n**workload={workload}, {n} requests, arrivals: {arrivals}**\n")
        header = ["engine", "runs", *(c[1] for c in COLS), "peak mem GB"]
        print("| " + " | ".join(header) + " |")
        print("|" + "---|" * len(header))
        for r in rs:
            cells = [engine_label(r), str(len(r["runs"]))]
            for key, _, fmt in COLS:
                v = _median(r["runs"], key)
                cells.append(fmt.format(v) if v is not None else "n/a")
            mem = r.get("peak_mem_gb")
            cells.append(f"{mem:.2f}" if mem else "n/a")
            print("| " + " | ".join(cells) + " |")
    env = rows[0]["env"]
    print("\nEnvironment: " + ", ".join(f"{k}={v}" for k, v in env.items()))


if __name__ == "__main__":
    main(sys.argv[1:])
