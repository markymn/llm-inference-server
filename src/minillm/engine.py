"""The engine loop: schedule -> run model -> sample -> update sequences, once per step.

    engine = Engine.from_pretrained(...)
    seq = engine.add_request(prompt_ids, SamplingParams(max_tokens=64))
    while engine.has_work():
        for out in engine.step():      # new tokens produced by this step
            ...

New requests can be added between any two steps (continuous batching): they join the
next step the scheduler admits them to, and finished ones leave immediately.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from minillm.config import DTYPES, resolve_model_dir
from minillm.kv.block_manager import BlockManager
from minillm.kv.paged_cache import PagedKVPool
from minillm.kv.radix_cache import RadixCache
from minillm.model.loader import load_model
from minillm.model.qwen2 import Qwen2ForCausalLM
from minillm.model_runner import ModelRunner
from minillm.sampler import sample
from minillm.scheduler import Scheduler, SchedulerConfig
from minillm.sequence import SamplingParams, Sequence, Status


@dataclass
class StepOutput:
    seq: Sequence
    token: int | None  # None if it finished without producing a token (rejected/aborted)
    finished: bool


@dataclass
class EngineStats:
    steps: int = 0
    prefill_steps: int = 0
    decode_steps: int = 0
    prefill_tokens: int = 0
    decode_tokens: int = 0
    peak_blocks_used: int = 0


class Engine:
    def __init__(
        self,
        model: Qwen2ForCausalLM,
        num_blocks: int,
        block_size: int = 16,
        sched_cfg: SchedulerConfig | None = None,
        enable_prefix_cache: bool = False,
    ) -> None:
        self.model = model
        device = next(model.parameters()).device
        dtype = next(model.parameters()).dtype
        self.blocks = BlockManager(num_blocks, block_size)
        self.pool = PagedKVPool(model.cfg, num_blocks, block_size, device, dtype)
        self.cache = RadixCache(self.blocks) if enable_prefix_cache else None
        self.scheduler = Scheduler(self.blocks, sched_cfg, self.cache)
        self.runner = ModelRunner(model, self.pool)
        self.eos_ids = model.cfg.eos_token_ids
        self.stats = EngineStats()
        self._seqs: dict[str, Sequence] = {}
        self._generators: dict[str, torch.Generator] = {}

    @classmethod
    def from_pretrained(
        cls,
        model: str,
        device: torch.device,
        dtype: str = "bfloat16",
        kv_cache_gb: float = 2.0,
        block_size: int = 16,
        sched_cfg: SchedulerConfig | None = None,
        enable_prefix_cache: bool = False,
    ) -> Engine:
        m = load_model(resolve_model_dir(model), device, DTYPES[dtype])
        per_block = PagedKVPool.bytes_per_block(m.cfg, block_size, DTYPES[dtype])
        num_blocks = int(kv_cache_gb * 2**30 // per_block)
        return cls(m, num_blocks, block_size, sched_cfg, enable_prefix_cache)

    # --- requests ----------------------------------------------------------------------

    def add_request(
        self, prompt_ids: list[int], params: SamplingParams, request_id: str | None = None
    ) -> Sequence:
        if not prompt_ids:
            raise ValueError("prompt must contain at least one token")
        seq = Sequence(list(prompt_ids), params)
        if request_id is not None:
            seq.request_id = request_id
        self._seqs[seq.request_id] = seq
        if params.temperature > 0:
            g = torch.Generator()
            g.manual_seed(params.seed if params.seed is not None else torch.seed())
            self._generators[seq.request_id] = g
        self.scheduler.add(seq)
        return seq

    def abort(self, request_id: str) -> None:
        seq = self._seqs.get(request_id)
        if seq is not None and not seq.is_finished:
            self.scheduler.finish(seq, "abort")
            self._forget(seq)

    def has_work(self) -> bool:
        return self.scheduler.has_work()

    def stats_line(self) -> str:
        sch = self.scheduler
        line = (
            f"steps={self.stats.steps} running={len(sch.running)} waiting={len(sch.waiting)} "
            f"blocks_used={self.blocks.num_used}/{self.blocks.num_blocks} "
            f"preemptions={sch.num_preemptions}"
        )
        if self.cache is not None:
            line += (
                f" prefix_hit_rate={sch.prefix_hit_rate:.1%} "
                f"({sch.prefix_hit_tokens}/{sch.prefix_query_tokens} tokens) "
                f"cached_blocks={self.cache.num_cached_blocks} "
                f"evicted_blocks={self.cache.num_evicted_blocks}"
            )
        return line

    # --- the loop ----------------------------------------------------------------------

    def step(self) -> list[StepOutput]:
        step, rejected = self.scheduler.schedule()
        outputs = [StepOutput(s, None, True) for s in rejected]
        for s in rejected:
            self._forget(s)
        if step is None:
            return outputs

        self.stats.steps += 1
        self.stats.peak_blocks_used = max(self.stats.peak_blocks_used, self.blocks.num_used)
        decoding = [s.num_tokens - s.num_cached == 1 for s in step.seqs]
        if step.is_prefill:
            self.stats.prefill_steps += 1
        if any(decoding):
            self.stats.decode_steps += 1
        for d, n in zip(decoding, step.num_feed, strict=True):
            if d:
                self.stats.decode_tokens += n
            else:
                self.stats.prefill_tokens += n

        logits = self.runner.run(step.seqs, step.num_feed)
        if step.is_prefill:  # M6: share prefixes with later arrivals
            self.scheduler.cache_computed(
                [s for s, d in zip(step.seqs, decoding, strict=True) if not d]
            )
        # A sequence part-way through a chunked prompt has nothing to sample yet.
        done = [i for i, s in enumerate(step.seqs) if s.num_cached == s.num_tokens]
        seqs = [step.seqs[i] for i in done]
        tokens = sample(
            logits[done],
            [s.params for s in seqs],
            [self._generators.get(s.request_id) for s in seqs],
        )
        for seq, tok in zip(seqs, tokens, strict=True):
            seq.output_ids.append(tok)
            reason = self._finish_reason(seq, tok)
            if reason is not None:
                self.scheduler.finish(seq, reason)
                self._forget(seq)
            outputs.append(StepOutput(seq, tok, reason is not None))
        return outputs

    def _finish_reason(self, seq: Sequence, tok: int) -> str | None:
        p = seq.params
        if not p.ignore_eos and (tok in self.eos_ids or tok in p.stop_token_ids):
            return "stop"
        if len(seq.output_ids) >= p.max_tokens:
            return "length"
        return None

    def _forget(self, seq: Sequence) -> None:
        self._seqs.pop(seq.request_id, None)
        self._generators.pop(seq.request_id, None)

    # --- convenience -------------------------------------------------------------------

    def generate(self, prompts: list[list[int]], params: SamplingParams) -> list[Sequence]:
        """Offline mode: submit everything, run to completion."""
        seqs = [self.add_request(p, params) for p in prompts]
        while self.has_work():
            self.step()
        assert all(s.status is Status.FINISHED for s in seqs)
        return seqs
