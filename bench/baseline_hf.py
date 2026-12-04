"""Naive Hugging Face baseline: `model.generate`, one request at a time or static batches.

Every request generates exactly its `max_tokens` (EOS is ignored via min_new_tokens) so
all engines do the same amount of work. In static-batch mode a batch runs until its
longest request is done; shorter requests count as finished when they hit their own
length, but the GPU keeps computing padding for them -- that waste is the point.

Usage:
  python bench/baseline_hf.py --mode sequential --num-requests 32
  python bench/baseline_hf.py --mode static --batch-size 8 --num-requests 32
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch
from tokenizers import Tokenizer
from transformers import AutoModelForCausalLM
from transformers.generation.streamers import BaseStreamer

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from env_info import env_info  # noqa: E402
from metrics import RequestTiming, summarize  # noqa: E402
from workloads import BenchRequest, mixed_workload  # noqa: E402

from minillm.config import DEFAULT_MODEL, DTYPES, pick_device, resolve_model_dir  # noqa: E402


class TimingStreamer(BaseStreamer):
    """Records a wall-clock timestamp each time generate() emits a decoding step."""

    def __init__(self, device: torch.device) -> None:
        self.device = device
        self.step_times: list[float] = []
        self.peak_mem = 0
        self._seen_prompt = False

    def put(self, value: torch.Tensor) -> None:
        # generate() calls put(prompt) once, then put(next_tokens.cpu()) per step; the
        # .cpu() copy already synchronized the device, so this timestamp is honest.
        if not self._seen_prompt:
            self._seen_prompt = True
            return
        self.step_times.append(time.perf_counter())
        if self.device.type == "mps":
            self.peak_mem = max(self.peak_mem, torch.mps.driver_allocated_memory())

    def end(self) -> None:
        pass


def run_batch(
    model, batch: list[BenchRequest], pad_id: int, device: torch.device
) -> list[list[float]]:
    """Generate for a batch (left-padded); return per-request token timestamps."""
    max_len = max(len(r.prompt_ids) for r in batch)
    ids = torch.full((len(batch), max_len), pad_id, dtype=torch.long)
    mask = torch.zeros((len(batch), max_len), dtype=torch.long)
    for i, r in enumerate(batch):
        ids[i, max_len - len(r.prompt_ids) :] = torch.tensor(r.prompt_ids)
        mask[i, max_len - len(r.prompt_ids) :] = 1
    n_new = max(r.max_tokens for r in batch)
    streamer = TimingStreamer(device)
    with torch.inference_mode():
        model.generate(
            input_ids=ids.to(device),
            attention_mask=mask.to(device),
            max_new_tokens=n_new,
            min_new_tokens=n_new,
            do_sample=False,
            repetition_penalty=1.0,
            temperature=None,
            top_p=None,
            top_k=None,
            pad_token_id=pad_id,
            streamer=streamer,
        )
    run_batch.peak_mem = max(getattr(run_batch, "peak_mem", 0), streamer.peak_mem)  # type: ignore[attr-defined]
    return [streamer.step_times[: r.max_tokens] for r in batch]


def serve(model, reqs: list[BenchRequest], batch_size: int, pad_id: int, device: torch.device):
    """Serve requests in arrival order, `batch_size` at a time (1 == sequential)."""
    t0 = time.perf_counter()
    timings = [RequestTiming(arrival=t0 + r.arrival_s) for r in reqs]
    i = 0
    while i < len(reqs):
        # Wait for the next request to arrive, then take everything that has arrived.
        now = time.perf_counter() - t0
        if reqs[i].arrival_s > now:
            time.sleep(reqs[i].arrival_s - now)
            now = time.perf_counter() - t0
        j = i + 1
        while j < len(reqs) and j - i < batch_size and reqs[j].arrival_s <= now:
            j += 1
        for k, times in zip(range(i, j), run_batch(model, reqs[i:j], pad_id, device), strict=True):
            timings[k].token_times = times
        i = j
    return timings, t0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--dtype", default="bfloat16", choices=list(DTYPES))
    ap.add_argument("--mode", default="sequential", choices=["sequential", "static"])
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--num-requests", type=int, default=32)
    ap.add_argument("--prompt-len", type=int, nargs=2, default=[32, 512])
    ap.add_argument("--output-len", type=int, nargs=2, default=[16, 256])
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, help="append a JSON line with the results here")
    args = ap.parse_args()

    device = pick_device(args.device)
    model_dir = resolve_model_dir(args.model)
    tok = Tokenizer.from_file(str(model_dir / "tokenizer.json"))
    pad_id = 151643  # <|endoftext|>, Qwen2's pad token
    model = AutoModelForCausalLM.from_pretrained(model_dir, dtype=DTYPES[args.dtype]).to(device)
    model.eval()
    bs = 1 if args.mode == "sequential" else args.batch_size

    reqs = mixed_workload(
        tok, args.num_requests, tuple(args.prompt_len), tuple(args.output_len), seed=args.seed
    )
    # Warmup: one short batch, not timed.
    warm = mixed_workload(tok, bs, (32, 64), (8, 8), seed=12345)
    run_batch(model, warm, pad_id, device)
    run_batch.peak_mem = 0  # type: ignore[attr-defined]
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    runs = []
    for r in range(args.runs):
        timings, t0 = serve(model, reqs, bs, pad_id, device)
        s = summarize(timings, t0)
        runs.append(s)
        scalars = {k: v for k, v in s.items() if not k.startswith("raw_")}
        print(f"run {r}: " + ", ".join(f"{k}={v:.2f}" for k, v in scalars.items()), flush=True)

    if device.type == "cuda":
        peak = torch.cuda.max_memory_allocated(device)
    else:
        peak = getattr(run_batch, "peak_mem", 0)
    result = {
        "engine": f"hf-{args.mode}",
        "env": env_info(device),
        "settings": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()},
        "warmup": "1 batch, untimed",
        "peak_mem_gb": peak / 2**30 if peak else None,
        "runs": runs,
    }
    print(json.dumps({k: v for k, v in result.items() if k != "runs"}, indent=1))
    if args.out:
        with args.out.open("a") as f:
            f.write(json.dumps(result) + "\n")


if __name__ == "__main__":
    main()
