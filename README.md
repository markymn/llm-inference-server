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
| M5 OpenAI-compatible HTTP API | in progress |
| M6 Radix-tree prefix cache | |
| M7 Benchmarks | |

## Setup

```
uv venv --python 3.11
uv pip install -e ".[ref,server,dev]"
pytest -q                       # tests marked `model` download Qwen2.5-0.5B (~1 GB)
```

Hugging Face `transformers` is used only to load the tokenizer and as the
correctness/baseline reference. The engine's forward pass is our own code.
