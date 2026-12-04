# Design

This file records what was built at each milestone, the key data structures, why this
design was chosen, and the alternatives considered. It's written so every part of the
engine can be explained without notes.

## M0: Setup and baseline

**What was built.** Project scaffolding (`pyproject.toml`, ruff, mypy, pytest, GitHub
Actions CI on CPU) and `bench/baseline_hf.py`, which runs Hugging Face `generate` on the
same model in two modes:

- **sequential**: one request at a time.
- **static batching**: up to `--batch-size` requests that have already arrived are
  left-padded into one batch, and the batch runs until its *longest* request finishes.

**Shared benchmark plumbing** (reused by every later benchmark, so all engines are
measured the same way):

- `bench/workloads.py` builds prompts from a fixed word list with a seeded RNG and cuts
  them to an exact token count. Every engine therefore sees identical token IDs.
- `bench/metrics.py` defines the metrics once:
  - TTFT = first output token time − request arrival time
  - TPOT = (last token time − first token time) / (output tokens − 1)
  - throughput = output tokens / (last token time − benchmark start)
  - Percentiles use nearest-rank (no interpolation).
- `bench/env_info.py` records the platform, PyTorch version, device, and GPU, driver,
  and CUDA versions (or Apple chip and RAM).

**Decisions.**

- *Fixed output lengths.* Each request generates exactly `max_tokens` tokens because EOS
  is ignored (`min_new_tokens = max_new_tokens`). Otherwise the engines would do
  different amounts of work depending on when the model happened to emit EOS, and the
  throughput numbers wouldn't be comparable. The engine benchmark (M7) will use the same
  rule.
- *Static-batch accounting.* In a static batch, a short request counts as finished when
  its own `max_tokens`-th token appears, but the batch keeps computing until the longest
  request is done. This wasted compute is the cost that continuous batching removes.
- *Honest timestamps.* Token timestamps are taken in a `BaseStreamer.put()` callback.
  `generate()` passes it `next_tokens.cpu()`, and that device-to-host copy already waits
  for the GPU, so each timestamp falls after the token really exists.
- *Greedy HF reference.* The model's `generation_config.json` turns on sampling
  (`temperature=0.7, top_p=0.8, top_k=20`) and `repetition_penalty=1.1`. Every HF call
  used as a reference therefore passes `do_sample=False, repetition_penalty=1.0` to get
  true greedy decoding.
- *Peak memory.* On CUDA this is `torch.cuda.max_memory_allocated`. MPS has no
  peak-memory counter, so the script samples `torch.mps.driver_allocated_memory()` after
  every decode step and keeps the maximum.

## M1: Our own Qwen2 forward pass, contiguous KV cache

**What was built.**

- `model/qwen2.py`: the Qwen2 decoder written from scratch. It has RMSNorm, rotary
  position embeddings (RoPE), grouped-query attention (GQA), and a SwiGLU MLP.
- `model/loader.py`: loads the safetensors weights.
- `kv/contiguous.py`: a contiguous KV cache.
- `generate.py`: a greedy decoding loop for a single request.

**Model math, one decoder layer:**

```
h = x + o_proj(Attention(RoPE(q_proj(RMSNorm(x))), RoPE(k_proj(.)), v_proj(.)))
y = h + down_proj(silu(gate_proj(RMSNorm(h))) * up_proj(RMSNorm(h)))
```

Qwen2.5-0.5B has 24 layers, hidden size 896, 14 query heads, 2 KV heads, and head_dim 64.
Under GQA each KV head serves 7 query heads, so the KV cache is 7× smaller than with full
multi-head attention. The q, k and v projections have biases and o_proj does not. The
input embedding and the LM head share one weight matrix ("tied").

**Key interface: `KVBackend.attend(layer, q, k, v)`.** The model never touches cache
memory directly. Each attention layer computes q, k and v, applies RoPE, and calls the
backend. The backend stores the new k and v, gathers everything the queries may see, and
returns the attention output. In M3 the backend changes from contiguous to paged without
any change to the model code. `begin_step()` reserves cache slots before each forward
call, so all 24 layers write to the same positions.

**Contiguous cache layout:** `k, v: [layers, batch, kv_heads, max_len, head_dim]`. Each
sequence reserves `max_len` slots up front. That waste is what paging removes.

**Decisions.**

- *Module names match the checkpoint* (`model.layers.N.self_attn.q_proj`, ...). Loading
  is then a plain `load_state_dict`, with no name-mapping table to get wrong.
- *Meta-device construction.* The model is built on `torch.device("meta")` and given the
  checkpoint tensors with `load_state_dict(assign=True)`. This skips random
  initialization of 0.5B parameters and avoids allocating memory twice. One trap: `assign`
  replaces the embedding's Parameter, which breaks the tie with the LM head. The loader
  re-ties them.
- *RoPE frequencies stay in fp32* even when the weights are bf16. The frequencies are
  derived rather than stored, so they're rebuilt after the dtype cast. RMSNorm also
  computes in fp32 and casts back, as the reference does.
- *Logits are computed only where needed.* `forward()` returns hidden states and
  `logits()` projects them. During prefill we project only the last position, which
  avoids a `[T, 151936]` matmul per prompt.
- *Attention uses `F.scaled_dot_product_attention` with an explicit boolean mask*, and
  KV heads are expanded with `repeat_interleave`. This is clear and runs on CPU, MPS and
  CUDA. A fused kernel is deferred to M8.

**Correctness, in `tests/test_m1_forward.py`, CPU fp32, 24 prompts.** The prompts mix
raw text, chat-templated text, and random token sequences of length 1, 5, 16, 17, 33 and
100.

- Prefill logits match HF with max abs diff < 1e-3. The observed value is **0.0**: both
  implementations run the same fp32 ops in the same order on CPU.
- 32-token greedy generations are token-identical to HF `generate` for all 24 prompts.
  Both sides stop on the same EOS set, `(151645, 151643)`.

**Alternatives considered.** Subclassing or monkey-patching HF modules was ruled out
because the plan forbids HF forward code and the engine needs to own the KV layout. Fused
QKV projection is a small speedup that would make weight loading less obvious, so it was
deferred.

## M2: Static batching

**What was built.** `greedy_generate_batch()` in `generate.py` runs several prompts as
one `[B, T]` batch on the contiguous cache.

**How padding works.**

- Prompts are **left-padded** to the longest prompt in the batch. Every row's last prompt
  token then sits in the same column, so a single `hidden[:, -1]` gives each row's
  next-token logits, and decode steps append one column to all rows together.
- `cache.valid[b, s]` records which slots hold real tokens. The attention mask is
  `causal & valid`: no query may attend to a padding key.
- RoPE positions are counted per row as `cumsum(valid) - 1`, so each row's first real
  token is at position 0, exactly as it would be if that prompt ran alone. Without this,
  padded rows would get shifted rotary angles and different outputs.
- *Padding queries attend to themselves.* A padding query that may see no key at all
  gives softmax over all −inf, which is NaN. That NaN would be written into the pad
  slot's K/V, and `0 × NaN = NaN` would then leak into real tokens' attention output even
  though those slots are masked. The mask therefore always includes the diagonal; the pad
  rows' outputs are discarded.
- Rows that hit EOS keep being computed until the whole batch is done; their extra
  tokens are dropped. This wasted work is what continuous batching removes in M4.

**Correctness, in `tests/test_m2_static_batch.py`.** All 24 test prompts were run in one
batch of 24 and again in batches of 5. The greedy outputs are token-identical to
single-request outputs, which M1 showed are identical to HF.

To check that the test is not vacuous, the padding mask was temporarily removed
(`causal & valid` → `causal`). The batch-of-24 test then fails.

**Alternatives considered.** Right padding keeps positions trivial but puts each row's
last token in a different column and leaves gaps between prompt and generated tokens.
Packing variable-length sequences without padding is what M3 and M4 do: a flattened
token batch with per-sequence block tables.

## M3: Paged KV cache

**Why KV memory is the bottleneck.** Every token a sequence has seen keeps a K and a V
vector in every layer:

`bytes per token = layers × 2 × kv_heads × head_dim × dtype_bytes`

For Qwen2.5-0.5B in bf16 that is 24 × 2 × 2 × 64 × 2 = **12 KiB per token**. Weights are
fixed at about 1 GB, but KV memory grows with batch size × sequence length, and so it
caps how many sequences can be decoded together. Batch size is what makes decoding
efficient (see M0).

The contiguous cache from M1 and M2 wastes this memory in two ways:

- **Reservation:** each sequence reserves `max_prompt + max_new` slots up front, even if
  it stops after 3 tokens.
- **External fragmentation:** finished sequences leave holes of various sizes, and a new
  sequence needs one contiguous run.

**Paging fixes both,** as virtual memory does in an OS:

- The pool is cut into fixed-size blocks of 16 token slots.
- Each sequence has a **block table** listing its blocks in logical order. Token `i`
  lives in block `table[i // 16]` at offset `i % 16`.
- Blocks are allocated only when a sequence crosses a block boundary, so the only waste
  is the unfilled tail of each sequence's last block: fewer than 16 slots per sequence.
- Any free block can serve any sequence, so there is no external fragmentation.

**Data structures.**

- `BlockManager` (`kv/block_manager.py`) is pure Python with no tensors, so it's
  unit-testable on its own. It holds a free list (`deque`), a ref count per block (for
  M6 prefix sharing), and block-table helpers:
  - `grow(table, n)` is all-or-nothing: it never leaves a half-grown table when the pool
    runs out.
  - `free_table(table)` releases a sequence's blocks.
- `PagedKVPool` (`kv/paged_cache.py`) is one preallocated tensor,
  `kv[layer, block, K|V, kv_head, offset, head_dim]`. It's allocated once at startup, so
  the engine never calls the allocator during serving.
- `PagedBatch` + `PagedKVBackend` (`attention/paged.py`) do the paged attention.
  `PagedBatch` is built once per step and reused by all 24 layers. It holds the block
  tables, the slot `(block, offset)` that each new token is written to, the attention
  mask, and each row's last-token column. `attend()` works in three steps:
  1. Scatter the new K/V into their slots.
  2. Gather each sequence's blocks in table order into a contiguous `[B, kv_heads, S, D]`.
  3. Run ordinary masked SDPA.

**The forward-pass layout** is `[B, T]` with right padding. `T` is the largest number of
new tokens any sequence brings this step: the prompt length during prefill, 1 during
decode. Unlike M2, padding is never written to the cache, because only the `N` real
tokens are scattered. Positions are explicit per sequence.

**Finished sequences leave immediately.** `paged_generate_batch` drops a sequence from
the batch as soon as it stops and frees its blocks. That's impossible with M2's
lockstep `[B, max_len]` slab, and it's the first step toward continuous batching.

**Results, from `tests/test_m3_paged.py`.** All 24 prompts, 24 new tokens each. Blocks are
handed out in **shuffled** order, so every sequence's blocks are scattered across the pool.

- Outputs are token-identical to HF at block sizes 16, 5 and 1.
- The pool is fully free at the end (no leaks).

Peak memory, as printed by the test:

| block size | peak blocks | tokens stored | slot utilization | slots reserved by M2's contiguous cache |
|---|---|---|---|---|
| 16 | 68 | 928 | 85.3% | 2976 |
| 5 | 194 | 928 | 95.7% | 2976 |
| 1 | 928 | 928 | 100% | 2976 |

**Choosing the block size.** Smaller blocks waste fewer slots but make block tables
longer and the gather more fine-grained. With 16 tokens a block is
2 × 2 × 16 × 64 × 2 B = 8 KiB per layer in bf16, and waste is below 15% on this
short-prompt test. It shrinks as sequences grow, because the waste is bounded per
sequence, not per token. 16 is also vLLM's default.

**Unit tests, in `tests/test_block_manager.py`:**

- allocate/free round trips and ref-counted sharing
- double free and incref of a free block are errors
- `blocks_needed` at 0, 1, 15, 16, 17, 32 and 33 tokens
- decode appends allocate only at block boundaries
- running out of blocks is all-or-nothing
- full pool, then free everything
- fragmentation: free every other sequence, then fit a 5-block sequence into the five
  scattered holes
- a 2,000-operation random alloc/free run that checks no blocks leak

**Known cost (to be measured in M7):** the pure-PyTorch gather copies each sequence's
whole K/V history in every layer and every step. A paged-attention kernel (FlashInfer,
Triton, vLLM's CUDA kernel) reads blocks in place. That's the M8 stretch item.

**Alternatives considered.**

- *Per-layer pool tensors* (the plan's wording). One 6-D tensor is equivalent, since
  each layer indexes `kv[layer]`, and it's a single allocation.
- *Writing the prompt with a contiguous copy when a block is fresh.* A small
  optimization that adds a second code path, so it was rejected for clarity.

## M4: Continuous batching scheduler

**Static vs. continuous batching.** A static batch is fixed when it starts, and it runs
until its *longest* member finishes. Requests that finish early leave idle rows, and new
arrivals wait for the whole batch. Continuous batching reschedules **every iteration**
(one forward pass): finished sequences leave right away, freeing their KV blocks, and
waiting requests join at the next step. Each forward pass reads all the weights once
regardless of batch size, so decoding is memory-bandwidth-bound and costs about the same
for 1 or 32 sequences. Keeping the batch full therefore raises throughput almost for
free.

**Components.**

| File | Role |
|---|---|
| `sequence.py` | `Sequence`: prompt, outputs, status (WAITING/RUNNING/PREEMPTED/FINISHED), sampling params, block table, `num_cached` |
| `scheduler.py` | Picks the next step's sequences; owns admission and preemption |
| `model_runner.py` | Builds `[B, T]` inputs and the `PagedBatch`, runs the model, returns last-token logits |
| `sampler.py` | Greedy / temperature / top-k / top-p, per request, seeded `torch.Generator` |
| `engine.py` | `step()` = schedule → run → sample → append/finish; `add_request`, `abort`, `generate` |

**The `num_cached` invariant.** `all_tokens[:num_cached]` have K/V in the cache, and the
next forward pass feeds `all_tokens[num_cached:]`. Three cases follow from this one
rule:

- **Fresh prefill:** `num_cached = 0`, so the whole prompt is fed.
- **Decode:** only the last sampled token is uncached, so one token is fed.
- **Resume after preemption:** `num_cached` was reset to 0, so the prompt plus all
  outputs so far are fed. One forward pass rebuilds the KV and yields the next token.

The model runner doesn't need to know which case it's handling.

**Scheduling policy, run every step:**

1. **Reject impossible requests.** A request that wouldn't fit even in an empty pool is
   finished with `"length"`. Otherwise it would block the FCFS queue forever.
2. **Prefill priority.** Requests are admitted in FCFS order while:
   - their blocks fit with a 1% free-block watermark kept back,
   - `max_num_seqs` running sequences isn't exceeded, and
   - the step's prompt tokens stay within `max_prefill_tokens`.

   If any are admitted, the step is prefill-only.
3. **Otherwise decode** all running sequences by one token.

Strict FCFS: if the head of the queue doesn't fit, nobody behind it is admitted. This
gives up some packing efficiency but never starves long prompts.

**Preemption by recompute.** During decode a sequence that crosses a block boundary
needs a new block. If none is free, the scheduler preempts the **most recently
admitted** running sequence: its blocks are freed, `num_cached` is set to 0, and it goes
to the **front** of the waiting queue. This repeats until the allocation fits. Newest
first is cheapest, because it has the least KV to rebuild, and it's fairest to older
requests.

- *Cost:* the victim's prefill is redone over prompt + generated tokens. That's wasted
  compute, plus extra latency for the victim.
- *Alternative:* swapping KV to CPU memory (vLLM supports this) keeps the work but costs
  PCIe transfers and a second memory pool. Recompute is simpler, and since prefill is
  compute-efficient it's usually cheap for short sequences.
- *Watermark:* without it, an admission can take the very last block, and the next
  decode step immediately preempts the just-admitted sequence (thrashing). The 1%
  watermark follows vLLM.
- *Edge case:* if the only running sequence holds the whole pool and still needs a
  block, it's finished with `"length"`.

**Prefill vs. decode.**

- **Prefill** processes `T` prompt tokens in one pass. Its matmuls are `[T, hidden]` ×
  weights, so arithmetic intensity grows with `T` and it's **compute-bound**.
- **Decode** processes one token per sequence. Each step must stream every weight and
  the sequence's whole KV history from memory to do roughly 2 FLOPs per weight per
  sequence, so it's **memory-bandwidth-bound**. Batching many sequences reuses each
  weight read and is the main lever.

Mixing prefill into decode steps (chunked prefill) is an M8 stretch item. With
prefill-priority steps, a burst of arrivals briefly pauses running decodes, which shows
up as TPOT spikes. M7 will measure this.

**Correctness, in `tests/test_m4_continuous.py`.** 220 requests:

- One in four uses a natural prompt and may stop on EOS; the rest are random 1–64-token
  prompts. Each has `max_tokens` between 1 and 20.
- Requests arrive 0–3 at a time between steps, and about 2% are cancelled at random.
- The pool is deliberately tiny: 48 blocks × 16 = 768 slots.

Results:

- All **218** non-aborted requests are token-identical to running that request alone,
  and single-request output equals HF (M1).
- **44 preemptions** happened, and every preempted request still matched after
  recompute.
- The pool peaked at 48/48 blocks and was completely free at the end, with every ref
  count back to 0.
- Engine stats: 238 steps (106 prefill, 132 decode), 7,734 prefill tokens (recompute
  included), 2,027 decode tokens.

**Scheduler unit tests, in `tests/test_scheduler.py`, using a fake model:**

- prefill priority
- preempting the newest sequence and requeueing it at the front
- rejecting a too-large request instead of deadlocking
- a lone sequence outgrowing the pool
- a 1,500-request randomized run with arrivals, aborts and preemption, checking block
  ownership invariants after every step

**Bug found and fixed.** `_schedule_decode` stored its result as `self.running` and
returned the same list object as the step's batch. When the engine finished a sequence,
`finish()` removed it from `running`, which shrank the list the engine was iterating.
The real engine crashed on a `zip(strict=True)` length mismatch. The fake-model test had
been skipping sequences silently. The scheduler now returns a copy, and a regression
assertion covers it.

**Alternatives considered.**

- *Decode priority* (vLLM v1, SGLang) mixes prefill chunks into decode batches under a
  token budget. It gives better TPOT but needs chunked prefill and mixed batches in one
  forward pass, which is more code. That's deferred to M8.
- *Priority or shortest-job-first* policies were ruled out: the plan says FCFS.

## M5: OpenAI-compatible HTTP API

**What was built.**

- `server/api.py`: FastAPI routes for `/v1/completions` and `/v1/chat/completions`
  (both with SSE streaming), plus `/v1/models` and `/health`.
- `server/async_engine.py`: connects the async request handlers to the blocking engine
  loop.
- `server/detokenizer.py`: incremental detokenization with stop strings.

**Threading model.** A forward pass is blocking GPU and CPU work, so the engine runs on
**one dedicated thread** and the asyncio event loop stays responsive.

```
handler ── inbox (queue.Queue: add/abort) ──► engine thread: drain inbox → step() → route tokens
handler ◄── per-request asyncio.Queue  ◄── loop.call_soon_threadsafe(put_nowait, event)
```

- The engine thread drains the inbox between steps, so a new HTTP request joins the
  running batch at the next iteration.
- When there's no work, the thread blocks on the inbox instead of spinning.
- Only the engine thread touches the engine, so there are no locks around scheduler
  state.
- `AsyncEngine.generate()` is an async generator. If its consumer stops early, its
  `finally` sends an abort. That happens on client disconnect, on a stop-string hit, and
  on server shutdown. The sequence's KV blocks are then freed on the next engine
  iteration.

**Incremental detokenization.** Each new token's text is computed by decoding all of the
output ids and diffing against what was already sent. That's O(n²) in output length but
simple and correct for byte-level BPE. Two kinds of text are held back:

- **Incomplete UTF-8.** A multi-byte character can be split across tokens, and the
  partial decode ends in U+FFFD.
- **Possible stop-string prefixes.** With `stop=["\nUser:"]` and text ending in `"\nUs"`,
  we can't yet know whether those characters are output or the start of a stop. The
  longest suffix that is a proper prefix of any stop string waits until it either
  completes the stop (then it's cut and the request aborted) or diverges (then it's
  released).

As a result, streamed output always concatenates to exactly the non-streamed output, and
both tests and the stop-string test check this.

**API decisions.**

- **Defaults follow OpenAI:** `temperature=1.0`, and `max_tokens=16` for completions.
  Chat defaults to the remaining context length.
- **Extensions vLLM also accepts:** `top_k` and `ignore_eos`.
- `n > 1` returns 400. Parameters are validated **before** the response starts, so a bad
  streaming request gets a proper 400 rather than a broken stream.
- `usage.completion_tokens` counts the tokens actually generated, not a re-tokenization
  of the text.
- `finish_reason` is `"stop"` for EOS or a stop string and `"length"` for `max_tokens`.

**Tests.**

- `tests/test_detokenizer.py` uses a fake byte-level tokenizer. It covers stop strings
  split across tokens (never leaked), a prefix that turns out not to be a stop (released),
  the earliest of several stops winning, split UTF-8, and skipped special tokens.
- `tests/test_m5_server.py` runs the **official `openai` client** against uvicorn:
  - completions and chat, both stream and non-stream, equal the engine's greedy output
  - streamed chunks concatenate to the non-streamed text
  - stop strings work, with and without streaming
  - 8 concurrent requests are correct and take fewer than 96 engine steps, which proves
    they were batched
  - a client disconnect mid-stream frees every KV block
  - `n=2` is rejected with 400

The real CLI (`python -m minillm.server.api`) was also smoke-tested with `curl` on MPS
in bf16.

**Alternatives considered.**

- *Run `step()` via `run_in_executor` from an asyncio task.* This works too, but every
  step pays for executor hand-offs, and the scheduler would be touched from more than one
  thread.
- *A separate engine process with ZMQ* (vLLM v1, SGLang). This isolates the GIL and
  tokenization from the engine, but it's more code. With one engine thread, the GIL cost
  is mostly the Python scheduling between kernels, which M7 will make visible.

## M6: Prefix caching with a radix tree

**The idea.** Many requests share a prefix: the same system prompt, few-shot examples,
or earlier turns of a chat. The K/V of a token depends only on the tokens before it, so
two requests with the same first N tokens have identical K/V for those N positions.
Caching them means the second request prefills only its suffix. That cuts TTFT and frees
compute for decoding.

**Data structure (`kv/radix_cache.py`).** A radix tree over token IDs whose unit is one
KV block. Token sequences are cut into **chunks** of `block_size` (16) tokens, and each
chunk is backed by exactly one block.

- A node holds a *run* of chunks (`key`), their blocks, its children (indexed by their
  first chunk), and a `last_access` time for LRU.
- Runs are compressed, and a node is **split** only where two cached sequences diverge.
  Splits always fall on chunk (block) boundaries.
- **Only full blocks are cached.** A sequence's partially filled last block is never
  shared. A sequence that reuses cached blocks starts writing at a block boundary in
  blocks it owns alone. Shared blocks are therefore read-only and **no copy-on-write**
  is needed.

**Operations.**

- `match(tokens)`: walk from the root one chunk at a time and return the blocks of the
  longest cached whole-chunk prefix.
- `insert(tokens, blocks)`: walk down, splitting a node if the new sequence diverges
  inside it. Chunks already in the tree keep the tree's block, and the caller's duplicate
  is simply released. New chunks adopt the caller's blocks.
- `evict(n)`: repeatedly remove the least-recently-used **leaf** whose blocks have ref
  count 1 (unused by any sequence). When a parent loses its last child and is itself
  unused, it becomes a candidate too, so eviction proceeds from the leaves upward.

**Ownership uses the same ref counts as M3.** The tree holds one ref per cached block,
and each sequence using a block holds another. That gives a single invariant, which the
randomized scheduler test checks exactly after every step:

> `ref_count[b] = (number of running sequences whose block table contains b) + (1 if b is in the tree)`

A block is free exactly when its count is 0, and evictable exactly when it's a leaf with
count 1.

**Scheduler integration (`scheduler.py`).**

- **On admission**, `_match_prefix`:
  - points the new sequence's block table at its cached prefix,
  - increfs those blocks immediately, so the eviction that follows can't take them,
  - sets `num_cached` to the matched length.

  The match is capped at `num_tokens − 1` because at least one token must be fed to get
  next-token logits. Thanks to the M4 `num_cached` invariant, the model runner then
  prefills just the suffix with no special code. If the sequence doesn't fit after all,
  the match is undone and the blocks stay in the cache.
- **Right after prefill**, `cache_computed` inserts the sequence's freshly computed full
  blocks while it keeps running. The tree takes its own ref and the sequence keeps its
  own. This was added in M7, after benchmarking showed a 0% hit rate for a burst of
  requests sharing a system prompt; see the M7 section.
- **On release** (finish, abort, *or preemption*), `_release` inserts the sequence's
  full computed blocks into the tree, then drops the sequence's refs. A preempted
  sequence therefore donates its KV to the cache. If those blocks aren't evicted before
  it resumes, the recompute becomes a cache hit.
- **On allocation**, `_ensure_free(n)` evicts LRU unused leaves when the free list is
  short. Cached blocks are effectively free memory that can be reclaimed on demand.

**Hit rate** is `prefix_hit_tokens / prefix_query_tokens`, counted over admitted
sequences. It's reported by `Engine.stats_line()`, which the server logs every 10 s
under load, along with cached and evicted block counts.

**Correctness and effect.**

- `tests/test_radix_cache.py` has unit tests covering:
  - whole-chunk matching, with partial chunks ignored
  - splitting on divergence, with the shared prefix stored once and duplicates freed
  - idempotent re-insert of matched blocks
  - LRU eviction order and the cascade to the parent
  - pinned blocks never being evicted
  - the randomized 1,500-request scheduler run with exact ref-count checks
- `tests/test_m6_prefix_cache.py` uses a ~100-token shared system prompt, 30 single-turn
  questions (including repeats), and 10 two-turn chats in a pool of only 40 blocks.
  - Outputs are **identical with the cache on and off**.
  - With the cache on, the prefix hit rate was **65.0%** (2,224 of 3,420 prompt tokens).
  - Prefill work dropped from **3,526 to 1,196 tokens**.
  - 15 blocks were evicted under memory pressure.
- `tests/test_m4_continuous.py` now also runs its 220-request random-arrival test with
  the cache on: 44 preemptions and 446 evicted blocks, and every output still equals
  the single-request result.

**Alternatives considered.**

- *Token-granular tree (SGLang, page size 1).* It catches every shared token, not just
  whole blocks, but needs either block size 1 or copy-on-write of partial blocks. With
  16-token blocks we lose at most 15 shareable tokens per request.
- *Hash-per-block cache (vLLM's automatic prefix caching).* Each full block is keyed by
  hash(prefix tokens), giving a flat dict instead of a tree. It's simpler to look up, but
  LRU eviction must still avoid evicting a block whose descendants are cached. The tree
  makes that leaf-first order natural, and the plan asked for a radix tree.
- *Evicting partial leaves.* Eviction removes a whole leaf even if fewer blocks are
  needed. That's slightly over-eager but simpler, and the evicted blocks become free
  anyway.

## M7: Benchmarks

**What was built.**

- `bench/run_bench.py`: an open-loop load generator for the engine. Arrival times are
  fixed in advance (Poisson at a given rate, or all at t=0). Between engine steps the
  driver submits every request whose time has passed, and it timestamps tokens right
  after the step that produced them.
- `bench/workloads.py` gained the multi-turn **chat** workload: a 512-token shared
  system prompt, with each turn containing the earlier ones.
- `bench/baseline_hf.py` now takes the same `--workload` and `--rate` arguments, so both
  engines are driven by identical request lists and arrival times.
- `bench/report.py` renders the JSONL as Markdown tables.
- `bench/profile_decode.py` breaks down a decode step.
- The matrices are `bench/run_m7_mps.sh` (dev Mac, run) and `bench/run_m7_gpu.sh`
  (rented GPU, **not yet run**).

**Why open-loop.** A closed-loop client sends its next request only after the last one
completes, so a slow server automatically receives less load and looks better than it
is. With open-loop arrivals, queueing shows up honestly as TTFT. HF static batching at
2 req/s is the clearest example: it delivers only 0.94 req/s and TTFT p50 reaches 19 s.

**What the benchmarks changed in the engine.**

1. **Paged-attention cost.** Profiling a decode step (batch 32, context 400) showed
   attention taking 52 of 73 ms in the forward pass. `repeat_interleave`-ing 2 KV heads
   up to 14 cost more than the attention itself, and the block gather copied twice (the
   index, then a permute+reshape). Two changes:
   - `F.scaled_dot_product_attention(enable_gqa=True)`, which broadcasts KV heads
     instead of copying them.
   - A **token-major block layout**, `kv[layer, block, K|V, offset, kv_head, dim]`, so
     the gathered `[B, blocks, 16, KVH, D]` is already `[B, tokens, KVH, D]` in memory
     and the transpose to `[B, KVH, tokens, D]` is a view. This departs from the
     head-major layout in the original plan and is justified by measurement.

   Together they cut the step from 97.5 to 58.9 ms, and offline throughput rose from
   235.6 to 274.5 tok/s. All correctness tests still pass.
2. **The prefix cache missed concurrent sharing.** Blocks entered the radix tree only
   when a sequence was released. With 64 chat requests arriving at once, all were
   admitted before any finished, so the hit rate was **0%** despite a shared 512-token
   system prompt. The fix, `Scheduler.cache_computed`, inserts blocks right after
   prefill. Requests admitted in later prefill steps of the same burst then reuse them:
   the hit rate rose to 74.3% and throughput by 37%. A scheduler regression test covers
   exactly this burst case. The ref-count invariant is unchanged, because the tree simply
   holds its ref earlier.

**Known weaknesses the numbers expose** (inputs to M8):

- **TPOT is 4–5× HF's under load.** Prefill-priority steps pause every running decode
  whenever prompts arrive, and the PyTorch gather makes a step's cost grow with
  batch × context. Chunked prefill addresses the first. A fused paged-attention kernel
  and CUDA graphs address the second: the non-attention forward is ~21 ms at batch 32,
  mostly per-kernel launch overhead on MPS.
- **About 14 ms per step outside the forward pass** goes to the LM head over a
  151,936-token vocabulary, sampling, and Python batch construction.
- **The KV pool is oversized for these workloads.** It's 2 GB, but active use peaked at
  27.5%, so peak-memory comparisons against HF are configuration, not need.

**Measurement hygiene, learned the hard way.**

- *Power state.* Laptop throttling moved absolute numbers by up to ~15% when the machine
  was plugged in mid-run. The matrix was rerun entirely on AC, and power source and Low
  Power Mode are now recorded in every result.
- *Variance between sessions* is about 6%. Only rows measured back to back are compared.

## M8 (stretch): Chunked prefill

**Problem.** In the M4 scheduler a waiting prompt always wins. Its prefill step runs
alone, up to `max_prefill_tokens=4096` tokens, while every running sequence waits. Under
load, decodes stall whenever requests arrive, and TPOT shows it (M7).

**Design.** Enabled with `SchedulerConfig(chunked_prefill=True, max_num_batched_tokens=N)`
(`--chunked-prefill N` on the server and in `bench/run_bench.py`). Each step has a budget
of N tokens, filled in this order:

1. **Every running sequence that is decoding gets its 1 token.** Decodes never sit out.
   Block growth and preemption are exactly M4's `_schedule_decode`. A sequence part-way
   through its prompt already owns all its blocks, so growth is a no-op for it.
2. **Sequences part-way through their prompt get their next chunk**, oldest first,
   `min(remaining, budget)` tokens each.
3. **New requests are admitted** FCFS with whatever budget is left, possibly only a
   partial chunk of their prompt.

`ScheduledStep.num_feed[i]` says how many tokens sequence *i* feeds, which is
`all_tokens[num_cached : num_cached + num_feed[i]]`. No new state was needed:
the M4 invariant "`num_cached` = tokens whose K/V are in the cache" already describes a
half-prefilled prompt. The paged attention metadata already took per-row context length
and new-token count, so a chunk starting at token 40 of a block that holds tokens 32–47
needs nothing special. The engine samples only for sequences whose prompt is now complete,
since a mid-prompt row's logits are meaningless.

**Decisions (simplest correct option, noted per the plan):**

- **Blocks for the whole prompt are allocated at admission**, not per chunk. Memory
  accounting, the watermark and preemption are unchanged from M4. The cost is that a
  long prompt reserves its blocks a few steps before it fills them.
- **A mixed step runs as two forward passes**, one for the decodes (T=1) and one for the
  chunks (right-padded). Our batches are padded rectangles, so one pass with 64 decode
  rows next to a 512-token chunk would compute 64×512 positions. The proper fix is a
  packed varlen layout: all tokens in one row with a block-diagonal mask, or a varlen
  attention kernel. That is future work, and it is why the GPU path would want
  FlashInfer or a Triton kernel.
- **No admission in a step that preempted.** Otherwise the sequence just evicted could be
  re-admitted into the space it freed, which is wasteful but not wrong.
- **Prefix-cache inserts happen for every prefill row** (`cache_computed`), so a long
  prompt's first chunks become shareable before its last chunk runs.
- **Off by default.** It's a latency/throughput trade-off (see RESULTS.md M8), not a
  free win.

**Tests.**

- A scheduler unit test pins the step composition: decodes first, chunk sizes follow the
  budget, nothing is sampled mid-prompt, and the rest of the budget goes to a new admission.
- The randomized fake-model scheduler and radix-cache ref-count tests are parametrized
  with chunking on.
- The M4 end-to-end test (220 requests, random arrivals, preemption, aborts, cache on and
  off) runs with a 40-token budget. Chunk boundaries then land mid-block, and every output
  is still token-identical to single-request greedy. Under chunking the pool is halved to
  24 blocks, because slower admission otherwise never preempts.

**What the measurements said (RESULTS.md M8).** On the M4 the gain was small. On the
mixed workload TPOT p50 didn't move and TTFT got worse; on the chat workload TPOT p50
fell 11% and TTFT rose. Offline throughput fell 5%. Two reasons:

- The prompts here are at most 512 tokens and arrive a few per second, so the stalls
  being removed were short.
- The two-pass mixed step pays the launch-bound forward overhead twice.

So the feature ships **off by default**, and the default-on version is logged as a
rejected optimization. The next step this points to is a single packed forward pass with
a varlen paged-attention kernel, which removes both the padding and the second pass. That
is the FlashInfer/Triton stretch option. Retesting on the GPU with longer prompts is the
other.
