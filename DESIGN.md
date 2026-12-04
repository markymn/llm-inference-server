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
