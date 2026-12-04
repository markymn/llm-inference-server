# Results

Every number here comes from a script in `bench/` that writes JSONL to `bench/results/`.
The tables are rendered by `bench/report.py` and pasted in unchanged. Nothing here is
estimated.

**Aggregation:** each configuration was run several times. Throughput and each latency
percentile are the **median across runs** of that run's value.

## M0: Hugging Face baseline (dev machine, Apple M4)

These are dev-machine numbers, used to check the harness and set a local reference point.
The headline GPU numbers come in M7.

- **Hardware:** Apple M4, 16 GB unified memory, PyTorch MPS backend
- **Software:** macOS 26.0.1, Python 3.11.18, PyTorch 2.15.0, transformers 5.26.0
- **Model:** Qwen/Qwen2.5-0.5B-Instruct, bfloat16
- **Workload:** `mixed_workload(seed=0)`, 32 requests. Prompts are uniform 32–512 tokens
  and outputs uniform 16–256 tokens, 4,834 output tokens in total. EOS is ignored, so each
  request generates exactly `max_tokens`.
- **Arrivals:** all requests arrive at t=0 (offline). TTFT therefore includes time spent
  queued behind earlier requests.
- **Warmup:** one untimed batch. **Runs:** 3.
- **Peak memory:** sampled from `torch.mps.driver_allocated_memory()` after each decode
  step. This includes the weights (~1 GB in bf16).

Commands:

```
python bench/baseline_hf.py --mode sequential --num-requests 32 --runs 3 --out bench/results/m0_baseline_mps.jsonl
python bench/baseline_hf.py --mode static --batch-size 8 --num-requests 32 --runs 3 --out bench/results/m0_baseline_mps.jsonl
python bench/report.py bench/results/m0_baseline_mps.jsonl
```

| engine | batch | runs | out tok/s | req/s | TTFT p50 ms | TTFT p99 ms | TPOT p50 ms | TPOT p99 ms | peak mem GB |
|---|---|---|---|---|---|---|---|---|---|
| hf-sequential | 1 | 3 | 80.3 | 0.53 | 27032 | 57313 | 11.8 | 12.3 | 1.05 |
| hf-static | 8 | 3 | 187.2 | 1.24 | 6816 | 20139 | 22.6 | 24.1 | 2.15 |

**What these numbers show:**

- **Throughput.** Static batching gives 2.3× the throughput of sequential. Each decode
  step reads all the weights once no matter how many sequences are in the batch, so
  batching spreads that memory traffic over 8 sequences.
- **Per-token latency.** TPOT about doubles (11.8 → 22.6 ms). Each step now does more
  work, including padding, and every request in a batch waits for the batch's longest
  request to finish.
- **Percentile bug found after these runs.** The first version of `percentile()` used
  `round()`, which picks the wrong rank at exact .5 boundaries (banker's rounding). For
  n=32 requests, both the old and the fixed formula select the same rank for p50 (16th)
  and p99 (32nd), so this table is unaffected. A unit test now covers the fix.
- **Run-to-run spread.** Across the 3 runs, throughput varied by less than 3% in both
  modes.

## Rejected optimizations

(none yet)
