"""Benchmark our engine with an open-loop load generator (Poisson arrivals).

Open loop: requests arrive on a schedule fixed in advance, whether or not the engine is
keeping up (as real users do). The driver loop, between engine steps, submits every
request whose arrival time has passed; timestamps are taken right after the step that
produced each token (step() ends with a device->host copy of the sampled ids, so the
token really exists at that time).

Usage:
  python bench/run_bench.py --workload mixed --num-requests 32 --rate 0
  python bench/run_bench.py --workload chat --num-requests 64 --rate 2 --prefix-cache
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

import torch
from tokenizers import Tokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from env_info import env_info  # noqa: E402
from metrics import RequestTiming, summarize  # noqa: E402
from workloads import BenchRequest, make_workload  # noqa: E402

from minillm.config import DEFAULT_MODEL, DTYPES, pick_device, resolve_model_dir  # noqa: E402
from minillm.engine import Engine  # noqa: E402
from minillm.scheduler import SchedulerConfig  # noqa: E402
from minillm.sequence import SamplingParams  # noqa: E402


def reset(engine: Engine) -> None:
    """Fresh state between runs: empty prefix cache, zeroed counters."""
    assert not engine.has_work()
    if engine.cache is not None:
        engine.cache.evict_all()
    s = engine.scheduler
    s.num_preemptions = s.prefix_query_tokens = s.prefix_hit_tokens = 0
    engine.stats = type(engine.stats)()


def serve(engine: Engine, reqs: list[BenchRequest]) -> tuple[list[RequestTiming], float, dict]:
    t0 = time.perf_counter()
    timings = [RequestTiming(arrival=t0 + r.arrival_s) for r in reqs]
    by_id: dict[str, int] = {}
    nxt = 0
    active_util: list[float] = []  # blocks held by running sequences / pool, per step
    while nxt < len(reqs) or engine.has_work():
        now = time.perf_counter() - t0
        while nxt < len(reqs) and reqs[nxt].arrival_s <= now:
            r = reqs[nxt]
            p = SamplingParams(max_tokens=r.max_tokens, ignore_eos=True)
            by_id[engine.add_request(r.prompt_ids, p).request_id] = nxt
            nxt += 1
        if not engine.has_work():
            time.sleep(max(0.0, reqs[nxt].arrival_s - (time.perf_counter() - t0)))
            continue
        outs = engine.step()
        t = time.perf_counter()
        held = sum(len(s.block_table) for s in engine.scheduler.running)
        active_util.append(held / engine.blocks.num_blocks)
        for o in outs:
            if o.token is not None:
                timings[by_id[o.seq.request_id]].token_times.append(t)
    sch = engine.scheduler
    extra = {
        "kv_active_util_mean": statistics.fmean(active_util),
        "kv_active_util_max": max(active_util),
        "peak_blocks_used": engine.stats.peak_blocks_used,
        "preemptions": sch.num_preemptions,
        "prefix_hit_rate": sch.prefix_hit_rate if engine.cache is not None else None,
        "prefill_tokens": engine.stats.prefill_tokens,
        "steps": engine.stats.steps,
    }
    return timings, t0, extra


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--dtype", default="bfloat16", choices=list(DTYPES))
    ap.add_argument("--workload", default="mixed", choices=["mixed", "chat"])
    ap.add_argument("--num-requests", type=int, default=32)
    ap.add_argument("--rate", type=float, default=0.0, help="req/s (Poisson); 0 = all at t=0")
    ap.add_argument("--prefix-cache", action="store_true")
    ap.add_argument("--kv-cache-gb", type=float, default=2.0)
    ap.add_argument("--max-num-seqs", type=int, default=64)
    ap.add_argument("--max-prefill-tokens", type=int, default=4096)
    ap.add_argument(
        "--chunked-prefill",
        type=int,
        default=0,
        metavar="TOKENS",
        help="M8: per-step token budget for chunked prefill; 0 = off",
    )
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()

    device = pick_device(args.device)
    model_dir = resolve_model_dir(args.model)
    tok = Tokenizer.from_file(str(model_dir / "tokenizer.json"))
    engine = Engine.from_pretrained(
        str(model_dir),
        device,
        args.dtype,
        kv_cache_gb=args.kv_cache_gb,
        sched_cfg=SchedulerConfig(
            max_num_seqs=args.max_num_seqs,
            max_prefill_tokens=args.max_prefill_tokens,
            chunked_prefill=args.chunked_prefill > 0,
            max_num_batched_tokens=args.chunked_prefill or 512,
        ),
        enable_prefix_cache=args.prefix_cache,
    )
    reqs = make_workload(args.workload, tok, args.num_requests, args.rate, args.seed)

    # Warmup (untimed): a few requests of assorted shapes.
    warm = make_workload("mixed", tok, 8, 0.0, seed=12345)
    for r in warm:
        engine.add_request(r.prompt_ids, SamplingParams(max_tokens=8, ignore_eos=True))
    while engine.has_work():
        engine.step()
    reset(engine)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    runs = []
    for i in range(args.runs):
        timings, t0, extra = serve(engine, reqs)
        s = summarize(timings, t0) | extra
        runs.append(s)
        shown = {k: v for k, v in s.items() if not k.startswith("raw_") and v is not None}
        print(f"run {i}: " + ", ".join(f"{k}={v:.3g}" for k, v in shown.items()), flush=True)
        reset(engine)

    if device.type == "cuda":
        peak = torch.cuda.max_memory_allocated(device) / 2**30
    elif device.type == "mps":
        peak = torch.mps.driver_allocated_memory() / 2**30
    else:
        peak = None
    result = {
        "engine": "minillm"
        + ("+prefix-cache" if args.prefix_cache else "")
        + (f"+chunked-{args.chunked_prefill}" if args.chunked_prefill else ""),
        "env": env_info(device),
        "settings": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()},
        "num_kv_blocks": engine.blocks.num_blocks,
        "warmup": "8 requests x 8 tokens, untimed",
        "peak_mem_gb": peak,
        "runs": runs,
    }
    if args.out:
        with args.out.open("a") as f:
            f.write(json.dumps(result) + "\n")


if __name__ == "__main__":
    main()
