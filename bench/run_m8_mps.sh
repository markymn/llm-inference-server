#!/usr/bin/env bash
# M8: chunked prefill vs the M7 engine, measured back to back in one session on the dev Mac.
# Usage: bash bench/run_m8_mps.sh [out.jsonl]
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-.venv/bin/python}
OUT=${1:-bench/results/m8_chunked_mps.jsonl}
N=64
RUNS=3

for BUDGET in 0 256 512; do
  $PY bench/run_bench.py --workload mixed --num-requests $N --rate 2 --runs $RUNS --chunked-prefill $BUDGET --out "$OUT"
done
for BUDGET in 0 256 512; do
  $PY bench/run_bench.py --workload chat --num-requests $N --rate 2 --runs $RUNS --prefix-cache --chunked-prefill $BUDGET --out "$OUT"
done
# Offline (all at t=0): what chunking costs in raw throughput.
for BUDGET in 0 512; do
  $PY bench/run_bench.py --workload mixed --num-requests $N --rate 0 --runs $RUNS --chunked-prefill $BUDGET --out "$OUT"
done
