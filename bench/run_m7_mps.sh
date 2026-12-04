#!/usr/bin/env bash
# The M7 benchmark matrix as run on the dev Mac (Apple M4, MPS). Appends to $OUT.
# Usage: bash bench/run_m7_mps.sh [out.jsonl]
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-.venv/bin/python}
OUT=${1:-bench/results/m7_mps.jsonl}
N=64
RUNS=3

# Workload (a): mixed lengths. Offline (all at t=0), then Poisson at 1 and 2 req/s.
for RATE in 0 1 2; do
  [ "$RATE" = 0 ] && $PY bench/baseline_hf.py --mode sequential --workload mixed --num-requests $N --rate $RATE --runs $RUNS --out "$OUT"
  $PY bench/baseline_hf.py --mode static --batch-size 8 --workload mixed --num-requests $N --rate $RATE --runs $RUNS --out "$OUT"
  $PY bench/run_bench.py --workload mixed --num-requests $N --rate $RATE --runs $RUNS --out "$OUT"
done

# Workload (b): multi-turn chat, 512-token shared system prompt. Offline and 2 req/s.
for RATE in 0 2; do
  $PY bench/baseline_hf.py --mode static --batch-size 8 --workload chat --num-requests $N --rate $RATE --runs $RUNS --out "$OUT"
  $PY bench/run_bench.py --workload chat --num-requests $N --rate $RATE --runs $RUNS --out "$OUT"
  $PY bench/run_bench.py --workload chat --num-requests $N --rate $RATE --runs $RUNS --prefix-cache --out "$OUT"
done
