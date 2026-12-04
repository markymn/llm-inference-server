#!/usr/bin/env bash
# The M7 benchmark matrix for a rented NVIDIA GPU (headline numbers). Appends to $OUT.
#   bash bench/run_m7_gpu.sh bench/results/m7_<gpu>.jsonl
#   python bench/report.py bench/results/m7_<gpu>.jsonl
# Larger than the Mac matrix: more requests and higher rates. If a rate saturates the HF
# baseline badly (TTFT grows without bound), that is a result -- record it, don't drop it.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-python}
OUT=${1:-bench/results/m7_gpu.jsonl}
N=${N:-256}
RUNS=${RUNS:-3}
KV_GB=${KV_GB:-8}
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv | tee -a "${OUT%.jsonl}.nvidia-smi.txt"

for RATE in 0 4 8 16; do
  [ "$RATE" = 0 ] && $PY bench/baseline_hf.py --mode sequential --workload mixed --num-requests 64 --rate 0 --runs $RUNS --out "$OUT"
  $PY bench/baseline_hf.py --mode static --batch-size 16 --workload mixed --num-requests $N --rate $RATE --runs $RUNS --out "$OUT"
  $PY bench/run_bench.py --workload mixed --num-requests $N --rate $RATE --runs $RUNS --kv-cache-gb $KV_GB --max-num-seqs 128 --out "$OUT"
done

for RATE in 0 8; do
  $PY bench/baseline_hf.py --mode static --batch-size 16 --workload chat --num-requests $N --rate $RATE --runs $RUNS --out "$OUT"
  $PY bench/run_bench.py --workload chat --num-requests $N --rate $RATE --runs $RUNS --kv-cache-gb $KV_GB --max-num-seqs 128 --out "$OUT"
  $PY bench/run_bench.py --workload chat --num-requests $N --rate $RATE --runs $RUNS --kv-cache-gb $KV_GB --max-num-seqs 128 --prefix-cache --out "$OUT"
done

# M8: chunked prefill vs. off, back to back, at the highest Poisson rate of each workload.
for BUDGET in 0 512 2048; do
  $PY bench/run_bench.py --workload mixed --num-requests $N --rate 8 --runs $RUNS --kv-cache-gb $KV_GB --max-num-seqs 128 --chunked-prefill $BUDGET --out "$OUT"
  $PY bench/run_bench.py --workload chat --num-requests $N --rate 8 --runs $RUNS --kv-cache-gb $KV_GB --max-num-seqs 128 --prefix-cache --chunked-prefill $BUDGET --out "$OUT"
done
