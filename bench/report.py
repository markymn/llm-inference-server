"""Render benchmark JSONL results as a Markdown table (for RESULTS.md).

Throughput / req/s: median across runs. Latency percentiles: median of per-run values.
Usage: python bench/report.py bench/results/m0_baseline_mps.jsonl
"""

from __future__ import annotations

import json
import statistics
import sys

COLS = [
    ("output_tok_per_s", "out tok/s", "{:.1f}"),
    ("req_per_s", "req/s", "{:.2f}"),
    ("ttft_p50_ms", "TTFT p50 ms", "{:.0f}"),
    ("ttft_p99_ms", "TTFT p99 ms", "{:.0f}"),
    ("tpot_p50_ms", "TPOT p50 ms", "{:.1f}"),
    ("tpot_p99_ms", "TPOT p99 ms", "{:.1f}"),
]


def main(path: str) -> None:
    with open(path) as f:
        rows = [json.loads(line) for line in f if line.strip()]
    header = ["engine", "batch", "runs", *(c[1] for c in COLS), "peak mem GB"]
    print("| " + " | ".join(header) + " |")
    print("|" + "---|" * len(header))
    for r in rows:
        s = r["settings"]
        batch = 1 if s.get("mode") == "sequential" else s.get("batch_size", "")
        cells = [r["engine"], str(batch), str(len(r["runs"]))]
        for key, _, fmt in COLS:
            cells.append(fmt.format(statistics.median(run[key] for run in r["runs"])))
        mem = r.get("peak_mem_gb")
        cells.append(f"{mem:.2f}" if mem else "n/a")
        print("| " + " | ".join(cells) + " |")
    env = rows[0]["env"]
    print("\nEnvironment: " + ", ".join(f"{k}={v}" for k, v in env.items()))


if __name__ == "__main__":
    main(sys.argv[1])
