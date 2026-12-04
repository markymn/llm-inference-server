# minillm

A small, from-scratch LLM inference server. It implements the core ideas behind vLLM and
SGLang (continuous batching, a paged KV cache, and radix-tree prefix caching) for
Qwen2.5-0.5B-Instruct. The goal is an engine that is correct, well tested, honestly
benchmarked, and small enough to explain end to end.

- `DESIGN.md`: the architecture and every design decision, milestone by milestone.
- `RESULTS.md`: all benchmark numbers, with hardware and methodology.

## Status

| Milestone | State |
|---|---|
| M0 Setup + HF baseline | done |
| M1 Own Qwen2 forward pass, contiguous KV cache | done |
| M2 Static batching | done |
| M3 Paged KV cache | done |
| M4 Continuous batching scheduler | done |
| M5 OpenAI-compatible HTTP API | done |
| M6 Radix-tree prefix cache | done |
| M7 Benchmarks | dev-machine (Apple M4) numbers done; NVIDIA GPU run pending |
| M8 (stretch) Chunked prefill | done, behind `--chunked-prefill N`; off by default (small TPOT gain on Apple M4, see RESULTS.md) |

## Headline results (dev machine: Apple M4, MPS, bf16, 64 requests)

All of these numbers come from `bench/`; methodology and every table are in `RESULTS.md`.
GPU numbers are pending.

| | HF `generate` (static bs=8) | minillm |
|---|---|---|
| Offline throughput, mixed lengths | 159 tok/s | **275 tok/s** (1.7×) |
| TTFT p50 at 1 req/s (Poisson) | 6,047 ms | **137 ms** |
| TTFT p50 at 2 req/s (Poisson) | 19,201 ms (saturated) | **193 ms** |
| TPOT p50 at 2 req/s | **24 ms** | 90 ms (see RESULTS.md: prefill-priority stalls) |

Prefix cache on a multi-turn chat workload with a 512-token shared system prompt, at
2 req/s: **85% prefix hit rate**, TTFT p50 drops from 496 to 73 ms, and TPOT p50 from
166 to 32 ms.

## Setup

```
uv venv --python 3.11
uv pip install -e ".[ref,server,dev]"
pytest -q                       # tests marked `model` download Qwen2.5-0.5B (~1 GB)
```

## Run the server

```
python -m minillm.server.api --device auto --dtype bfloat16 --kv-cache-gb 2 --port 8000
```

Any OpenAI client then works against it:

```python
from openai import OpenAI

client = OpenAI(base_url="http://localhost:8000/v1", api_key="unused")
for chunk in client.chat.completions.create(
    model="qwen", messages=[{"role": "user", "content": "Hi!"}], stream=True
):
    print(chunk.choices[0].delta.content or "", end="")
```

Hugging Face `transformers` is used only to load the tokenizer and as the
correctness/baseline reference. The engine's forward pass is our own code.
