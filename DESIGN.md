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
