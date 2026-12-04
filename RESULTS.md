# Results

Every number here comes from a script in `bench/` that writes JSONL to `bench/results/`.
The tables are rendered by `bench/report.py` and pasted in unchanged. Nothing here is
estimated.

**Aggregation:** each configuration was run several times. Throughput and each latency
percentile are the **median across runs** of that run's value.

## M0: Hugging Face baseline (dev machine, Apple M4)

These are dev-machine numbers, used to check the harness and set a local reference point.
They were recorded before the scripts logged the power source (AC vs. battery), so they
are superseded by the M7 tables below.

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

## M7: Engine vs. HF baseline (dev machine, Apple M4)

**Status:** these are **dev-machine numbers**. Headline numbers on a rented NVIDIA GPU are
still to be run, with `bench/run_m7_gpu.sh`. The engine has not yet been run on CUDA.

**Methodology:**

- **Hardware:** Apple M4, 16 GB, PyTorch MPS backend. Runs were on AC power with Low
  Power Mode off; both are now recorded in each JSONL row.
- **Software:** macOS 26.0.1, Python 3.11.18, PyTorch 2.15.0, transformers 5.26.0.
- **Model:** Qwen2.5-0.5B-Instruct, bfloat16.
- **Requests:** 64 per configuration. EOS is ignored (`ignore_eos`, or `min_new_tokens`
  for HF), so every request generates exactly its `max_tokens`.
- **Runs:** 3 per configuration. Every value is the median across runs of that run's
  value. Raw per-request TTFT and TPOT are in the JSONL.
- **Warmup:** untimed. HF gets one batch; our engine gets 8 requests × 8 tokens.
- **Prefix cache:** emptied between runs.
- **Load generator:** open-loop (`bench/run_bench.py`). Arrival times are fixed in
  advance as Poisson at the given rate, or all at t=0 for "offline". TTFT counts from
  each request's scheduled arrival.
- **Engine settings:** KV pool 2 GB (10,922 blocks of 16 tokens), `max_num_seqs=64`,
  `max_prefill_tokens=4096`.
- **HF baseline:** `generate()` with static batches of up to 8 requests that have
  already arrived, or one request at a time ("sequential").

**Workloads**, from `bench/workloads.py`, are seeded and identical for every engine:

- **mixed:** prompts uniform 32–512 tokens and outputs uniform 16–256 tokens. 9,574
  output tokens in total.
- **chat:** 16 conversations × 4 turns sharing one 512-token system prompt. Turn k's
  prompt contains all earlier turns: user messages of 16–64 tokens and 64-token synthetic
  assistant replies. Outputs are 32–128 tokens, 4,969 output tokens in total. Requests
  are ordered turn by turn.

Commands:

```
bash bench/run_m7_mps.sh bench/results/m7_mps.jsonl
python bench/report.py bench/results/m7_mps.jsonl
```

**KV util mean** is the fraction of the pool's blocks held by running sequences,
averaged over engine steps.

**workload=mixed, 64 requests, arrivals: all at t=0 (offline)**

| engine | runs | out tok/s | req/s | TTFT p50 ms | TTFT p99 ms | TPOT p50 ms | TPOT p99 ms | KV util mean | prefix hit | peak mem GB |
|---|---|---|---|---|---|---|---|---|---|---|
| HF sequential | 3 | 79.8 | 0.53 | 57606 | 117687 | 11.9 | 12.3 | n/a | n/a | 1.05 |
| HF static bs=8 | 3 | 159.4 | 1.07 | 23577 | 53699 | 23.4 | 25.0 | n/a | n/a | 2.16 |
| minillm | 3 | 274.5 | 1.83 | 8749 | 12590 | 130.0 | 360.1 | 7.9% | n/a | 4.04 |

**workload=mixed, 64 requests, arrivals: Poisson 1 req/s**

| engine | runs | out tok/s | req/s | TTFT p50 ms | TTFT p99 ms | TPOT p50 ms | TPOT p99 ms | KV util mean | prefix hit | peak mem GB |
|---|---|---|---|---|---|---|---|---|---|---|
| HF static bs=8 | 3 | 135.3 | 0.90 | 6047 | 14790 | 23.0 | 24.9 | n/a | n/a | 2.13 |
| minillm | 3 | 148.1 | 0.99 | 137 | 305 | 30.6 | 59.5 | 1.0% | n/a | 4.03 |

**workload=mixed, 64 requests, arrivals: Poisson 2 req/s**

| engine | runs | out tok/s | req/s | TTFT p50 ms | TTFT p99 ms | TPOT p50 ms | TPOT p99 ms | KV util mean | prefix hit | peak mem GB |
|---|---|---|---|---|---|---|---|---|---|---|
| HF static bs=8 | 3 | 141.1 | 0.94 | 19201 | 34155 | 23.7 | 25.4 | n/a | n/a | 2.13 |
| minillm | 3 | 229.5 | 1.53 | 193 | 591 | 89.9 | 129.7 | 3.3% | n/a | 4.05 |

**workload=chat, 64 requests, arrivals: all at t=0 (offline)**

The `minillm+prefix-cache` row here was measured *before* the prefix-cache fix described
under "Findings" (0% hit rate). The post-fix numbers are in the next section.

| engine | runs | out tok/s | req/s | TTFT p50 ms | TTFT p99 ms | TPOT p50 ms | TPOT p99 ms | KV util mean | prefix hit | peak mem GB |
|---|---|---|---|---|---|---|---|---|---|---|
| HF static bs=8 | 3 | 105.7 | 1.36 | 17777 | 43881 | 24.6 | 27.1 | n/a | n/a | 2.07 |
| minillm | 3 | 153.0 | 1.97 | 7832 | 18610 | 265.8 | 571.8 | 16.8% | n/a | 4.05 |
| minillm+prefix-cache (pre-fix) | 3 | 153.1 | 1.97 | 7894 | 18564 | 267.1 | 573.8 | 16.8% | 0.0% | 4.05 |

**workload=chat, 64 requests, arrivals: Poisson 2 req/s** (cache row is pre-fix)

| engine | runs | out tok/s | req/s | TTFT p50 ms | TTFT p99 ms | TPOT p50 ms | TPOT p99 ms | KV util mean | prefix hit | peak mem GB |
|---|---|---|---|---|---|---|---|---|---|---|
| HF static bs=8 | 3 | 106.2 | 1.37 | 8437 | 15419 | 24.2 | 25.3 | n/a | n/a | 2.12 |
| minillm | 3 | 133.5 | 1.72 | 481 | 2376 | 165.4 | 302.9 | 6.2% | n/a | 4.05 |
| minillm+prefix-cache (pre-fix) | 3 | 150.9 | 1.94 | 77 | 251 | 37.3 | 63.6 | 2.2% | 79.7% | 4.05 |

### Prefix cache after the insert-after-prefill fix

Cache off and on were rerun back to back after the fix. Same settings; results in
`bench/results/m7_prefixfix_mps.jsonl`.

**workload=chat, 64 requests, arrivals: all at t=0 (offline)**

| engine | runs | out tok/s | req/s | TTFT p50 ms | TTFT p99 ms | TPOT p50 ms | TPOT p99 ms | KV util mean | prefix hit | peak mem GB |
|---|---|---|---|---|---|---|---|---|---|---|
| minillm | 3 | 162.4 | 2.09 | 7302 | 17225 | 252.0 | 529.7 | 16.8% | n/a | 4.05 |
| minillm+prefix-cache | 3 | 223.2 | 2.87 | 5133 | 7736 | 164.6 | 243.9 | 16.9% | 74.3% | 4.05 |

**workload=chat, 64 requests, arrivals: Poisson 2 req/s**

| engine | runs | out tok/s | req/s | TTFT p50 ms | TTFT p99 ms | TPOT p50 ms | TPOT p99 ms | KV util mean | prefix hit | peak mem GB |
|---|---|---|---|---|---|---|---|---|---|---|
| minillm | 3 | 132.1 | 1.70 | 496 | 2545 | 166.2 | 306.5 | 6.2% | n/a | 4.05 |
| minillm+prefix-cache | 3 | 150.8 | 1.94 | 73 | 277 | 32.2 | 62.1 | 2.1% | 85.3% | 4.05 |

### What these numbers show (and don't)

- **Throughput, offline mixed workload.** 274.5 tok/s, which is 3.4× HF sequential and
  1.7× HF static batching. Continuous batching keeps up to 64 sequences in each decode
  step, and finished sequences free their slot immediately instead of padding a static
  batch.
- **Latency under load.**
  - At 1 req/s both systems keep up (≈1 req/s delivered), but TTFT p50 is 137 ms against
    6,047 ms for HF. HF requests wait for the current static batch to finish; ours join
    at the next step.
  - At 2 req/s HF saturates (0.94 req/s delivered, TTFT p50 19 s), while ours keeps up
    (1.53 req/s, with arrivals ending after about 32 s) with TTFT p50 193 ms.
- **TPOT is worse than HF's.** At 2 req/s our TPOT p50 is 90 ms against HF's 24 ms, and
  offline it's 130 ms. There are two causes:
  1. Each decode step carries a much larger batch: up to 64 sequences against 8. On this
     GPU, with a PyTorch gather-based attention, a step's cost grows with batch × context.
  2. **Prefill-priority scheduling pauses all running decodes** whenever new prompts
     arrive. That's visible as TPOT p99 far above p50.

  Chunked prefill (M8) targets the second cause. A real paged-attention kernel and CUDA
  graphs target the first.
- **Prefix caching**, on the chat workload after the fix:
  - *Offline:* the hit rate is 74.3%, so 74% of prompt tokens were never recomputed.
    Throughput rises from 162 to 223 tok/s (+37%) and TTFT p99 from 17.2 to 7.7 s.
  - *At 2 req/s:* the hit rate is 85.3%. TTFT p50 drops from 496 to 73 ms, and TPOT p50
    from 166 to 32 ms. With less prefill, decodes are paused less often.
- **Peak memory is higher for our engine *by configuration*.** It preallocates a 2 GB KV
  pool, but the pool was mostly idle: mean active use was 1–17%. With all 64 offline
  mixed requests running at once, use peaked at 11.3%, about 230 MB. A pool of roughly
  0.6 GB would serve these workloads; the offline chat run's peak was 27.5%, about
  550 MB. A fair equal-memory comparison should size the
  pool to match HF's peak; that's not done yet.
- **Variance between sessions.** The cache-off chat configuration measured 153.0 tok/s in
  the matrix and 162.4 tok/s in the back-to-back rerun, about 6% apart under the same
  settings, likely thermal. Compare rows within one table, not across tables.
- **Power state matters.** A first attempt at this matrix was abandoned when the laptop
  was plugged in partway through. Absolute numbers shifted by up to about 15%, though the
  ratios between engines held. Only the all-AC rerun is reported, and the power source
  is now recorded with every result.

## M8: Chunked prefill (dev machine, Apple M4)

Produced by `bench/run_m8_mps.sh` into `bench/results/m8_chunked_mps.jsonl`, rendered with
`bench/report.py`. Same model, dtype (bf16), 2 GB KV pool, `max_num_seqs=64`, warmup and
seeds as M7. 3 runs per row, median across runs, AC power throughout. All rows were
measured back to back in one session. `chunked-N` means `--chunked-prefill N`, a per-step
token budget of N.

**workload=mixed, 64 requests, arrivals: Poisson 2 req/s**

| engine | runs | out tok/s | req/s | TTFT p50 ms | TTFT p99 ms | TPOT p50 ms | TPOT p99 ms | KV util mean | prefix hit | peak mem GB |
|---|---|---|---|---|---|---|---|---|---|---|
| minillm | 3 | 248.3 | 1.66 | 145 | 349 | 65.2 | 88.2 | 2.8% | n/a | 4.05 |
| minillm+chunked-256 | 3 | 246.1 | 1.64 | 282 | 618 | 67.5 | 95.2 | 2.8% | n/a | 3.04 |
| minillm+chunked-512 | 3 | 248.1 | 1.66 | 193 | 523 | 65.3 | 88.0 | 2.7% | n/a | 3.05 |

**workload=chat, 64 requests, arrivals: Poisson 2 req/s**

| engine | runs | out tok/s | req/s | TTFT p50 ms | TTFT p99 ms | TPOT p50 ms | TPOT p99 ms | KV util mean | prefix hit | peak mem GB |
|---|---|---|---|---|---|---|---|---|---|---|
| minillm+prefix-cache | 3 | 150.4 | 1.94 | 72 | 291 | 36.4 | 60.2 | 2.3% | 85.3% | 4.05 |
| minillm+prefix-cache+chunked-256 | 3 | 151.4 | 1.95 | 100 | 341 | 32.2 | 57.1 | 2.1% | 85.3% | 3.05 |
| minillm+prefix-cache+chunked-512 | 3 | 151.3 | 1.95 | 100 | 253 | 32.3 | 57.2 | 2.1% | 85.3% | 3.05 |

**workload=mixed, 64 requests, arrivals: all at t=0 (offline)**

| engine | runs | out tok/s | req/s | TTFT p50 ms | TTFT p99 ms | TPOT p50 ms | TPOT p99 ms | KV util mean | prefix hit | peak mem GB |
|---|---|---|---|---|---|---|---|---|---|---|
| minillm | 3 | 329.0 | 2.20 | 6702 | 9758 | 109.9 | 290.9 | 7.9% | n/a | 4.04 |
| minillm+chunked-512 | 3 | 312.3 | 2.09 | 5938 | 12157 | 112.6 | 285.9 | 7.0% | n/a | 4.08 |

Environment: platform=macOS-26.0.1-arm64-arm-64bit, python=3.11.18, torch=2.15.0, device=mps, chip=Apple M4, ram_gb=16, power=AC, low_power_mode=0

### What these numbers show

- **Chunked prefill didn't fix TPOT on the mixed workload.** At 2 req/s, TPOT p50 is
  65.2 ms without chunking, 65.3 ms with a 512 budget, and 67.5 ms with 256. TTFT got
  worse: p50 went from 145 to 193 and 282 ms, and p99 from 349 to 523 and 618 ms. A new
  prompt now takes several steps to finish prefilling, and each of those steps also
  carries the decode batch.
- **A small TPOT gain on the chat workload with the prefix cache.** TPOT p50 fell from
  36.4 to 32.2 ms (−11%), but TTFT p50 rose from 72 to 100 ms. The p99 changes (60.2 to
  57.1 ms) are within this machine's ~6% session-to-session variance.
- **Offline throughput drops 5%** (329.0 to 312.3 tok/s). Prefill runs in 512-token
  pieces instead of 4096-token batches, so there are more, smaller forward passes.
- **Why the win is small here.** Prefill is short on this workload: prompts are at most
  512 tokens, and only a few arrive per second. So the stalls that chunking removes were
  never long. Meanwhile a mixed step costs *two* forward passes (decodes, then chunks; see
  DESIGN.md M8). On MPS a forward pass is dominated by per-kernel launch overhead (~21 ms
  of non-attention work at batch 32, M7), so the second pass eats most of what chunking
  saves. The expected payoff needs a single packed forward (a varlen attention kernel)
  and/or longer prompts. Both are worth retesting on the GPU.
- **Peak memory** read 3.05 GB with chunking against 4.05 GB without in all four Poisson
  configurations, but not offline (4.08 vs 4.04 GB). This is the MPS driver's allocated
  memory, which includes the allocator's cache. I can't attribute the gap to the
  activation bound with confidence, so it isn't claimed as a win.
- **Unexplained difference from M7.** This session's unchunked engine measured 329.0 tok/s
  offline and a TPOT p50 of 65.2 ms at 2 req/s. M7 measured 274.5 tok/s and 90 ms for the
  same settings, and the unchunked code path is unchanged apart from refactoring. That is
  a much larger gap than the ~6% variance seen before, and it's unexplained. It
  reinforces the M7 rule: compare rows within one table, measured back to back. The M7
  headline numbers stay as measured.

**Decision:** chunked prefill stays in the codebase, tested and token-identical, but
**off by default**. See "Rejected optimizations".

## Optimization log

| change | measured by | before | after | kept? |
|---|---|---|---|---|
| SDPA `enable_gqa=True` instead of `repeat_interleave` of KV heads, **plus** token-major block layout `[block, K/V, offset, kv_head, dim]` so the block gather is a view instead of a permute+copy | `bench/profile_decode.py` (batch 32, ctx 400): one decode step | 97.5 ms | 58.9 ms | yes |
| (same change) | `bench/run_bench.py` mixed, 64 req, offline: out tok/s (before: commit c4b5e58, `bench/results/m7_opt_before_mps.jsonl`) | 235.6 | 274.5 | yes |
| Prefix cache: also insert blocks **right after prefill**, not only when a sequence finishes | chat workload, offline: prefix hit rate / out tok/s | 0.0% / 162.4 | 74.3% / 223.2 | yes (bug fix) |

The decode-step breakdown that motivated the first change, from
`bench/profile_decode.py` before the change:

- Non-attention model work: 21.1 ms.
- Attention: 51.8 ms. About 20 ms of that was the gather, and about 27 ms was
  `repeat_interleave` + SDPA. Expanding 2 KV heads to 14 by copying cost more than the
  attention math itself.
- The remaining ~14 ms of each step goes to the LM head, sampling, and Python-side
  batch construction. Not yet optimized.

## Rejected optimizations

| change | measured by | result | why rejected |
|---|---|---|---|
| Chunked prefill **on by default** (budget 256 or 512 tokens per step) | `bench/run_m8_mps.sh`, back to back | mixed @2 req/s: TPOT p50 unchanged (65.2 → 65.3 ms at 512), TTFT p50 145 → 193 ms; chat @2 req/s with prefix cache: TPOT p50 36.4 → 32.2 ms, TTFT p50 72 → 100 ms; offline throughput −5% | On this machine and these workloads it trades TTFT and throughput for little or no TPOT. Kept as an option (`--chunked-prefill N`), to retest on the GPU with longer prompts.
