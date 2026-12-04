"""OpenAI-compatible HTTP API: /v1/completions and /v1/chat/completions (+ SSE streaming).

Run:  python -m minillm.server.api --device cuda --kv-cache-gb 8
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, Field

from minillm.config import DEFAULT_MODEL
from minillm.sequence import SamplingParams
from minillm.server.async_engine import AsyncEngine
from minillm.server.detokenizer import IncrementalDetokenizer


class _CommonParams(BaseModel):
    model: str = DEFAULT_MODEL
    max_tokens: int | None = None
    temperature: float = 1.0  # OpenAI's default
    top_p: float = 1.0
    stop: str | list[str] | None = None
    stream: bool = False
    seed: int | None = None
    n: int = 1
    # Extensions (also accepted by vLLM):
    top_k: int = 0
    ignore_eos: bool = False


class CompletionRequest(_CommonParams):
    prompt: str | list[int]
    max_tokens: int | None = 16  # OpenAI's default for completions


class ChatMessage(BaseModel):
    role: str
    content: str


class ChatRequest(_CommonParams):
    messages: list[ChatMessage] = Field(min_length=1)


def create_app(engine: AsyncEngine, tokenizer: Any, model_name: str = DEFAULT_MODEL) -> FastAPI:
    max_len = engine.engine.model.cfg.max_position_embeddings

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        engine.start()
        yield
        engine.shutdown()

    # FastAPI's built-in OpenTelemetry hooks are unused here, and FastAPI 0.165 +
    # opentelemetry-api 1.46 crash in them on every request (seen in CI), so turn them off.
    app = FastAPI(
        title="minillm",
        lifespan=lifespan,
        telemetry={"tracing": False, "metrics": False, "logs": False},
    )

    def to_params(req: _CommonParams, prompt_len: int, default_max: int) -> SamplingParams:
        if req.n != 1:
            raise HTTPException(400, "only n=1 is supported")
        if prompt_len == 0:
            raise HTTPException(400, "prompt is empty")
        max_tokens = req.max_tokens if req.max_tokens is not None else default_max
        max_tokens = min(max_tokens, max_len - prompt_len)
        if max_tokens <= 0:
            raise HTTPException(400, f"prompt ({prompt_len} tokens) exceeds context {max_len}")
        return SamplingParams(
            max_tokens=max_tokens,
            temperature=req.temperature,
            top_p=req.top_p,
            top_k=req.top_k,
            ignore_eos=req.ignore_eos,
            seed=req.seed,
        )

    async def run(prompt_ids: list[int], params: SamplingParams, stop: list[str], usage: dict):
        """Yield (text_delta, finish_reason or None); counts tokens into usage."""
        detok = IncrementalDetokenizer(tokenizer, stop)
        async for ev in engine.generate(prompt_ids, params):
            if ev.error:
                raise RuntimeError(ev.error)
            delta = ""
            if ev.token is not None:
                usage["completion_tokens"] += 1
                delta = detok.add(ev.token)
            if detok.stopped:
                yield delta, "stop"  # leaving the loop aborts the request upstream
                return
            if ev.finished:
                reason = "stop" if ev.finish_reason == "stop" else "length"
                yield delta + detok.flush(), reason
                return
            if delta:
                yield delta, None

    async def complete(
        prompt_ids: list[int], req: _CommonParams, default_max: int, chat: bool
    ) -> Any:
        params = to_params(req, len(prompt_ids), default_max)  # 400s before any streaming
        stop = [req.stop] if isinstance(req.stop, str) else (req.stop or [])
        usage = {"prompt_tokens": len(prompt_ids), "completion_tokens": 0}
        gen = run(prompt_ids, params, stop, usage)
        rid = f"{'chatcmpl' if chat else 'cmpl'}-{time.time_ns()}"
        created = int(time.time())
        obj = "chat.completion" if chat else "text_completion"

        def choice(text: str, reason: str | None, stream: bool, first: bool = False) -> dict:
            if not chat:
                return {"index": 0, "text": text, "logprobs": None, "finish_reason": reason}
            key = "delta" if stream else "message"
            msg: dict[str, str] = {"content": text}
            if first or not stream:
                msg["role"] = "assistant"
            return {"index": 0, key: msg, "finish_reason": reason}

        if req.stream:

            async def sse() -> AsyncIterator[str]:
                first = True
                async for text, reason in gen:
                    chunk = {
                        "id": rid,
                        "object": obj + (".chunk" if chat else ""),
                        "created": created,
                        "model": model_name,
                        "choices": [choice(text, reason, stream=True, first=first)],
                    }
                    first = False
                    yield f"data: {json.dumps(chunk)}\n\n"
                yield "data: [DONE]\n\n"

            return StreamingResponse(sse(), media_type="text/event-stream")

        parts, reason = [], None
        async for text, r in gen:
            parts.append(text)
            reason = r
        return JSONResponse(
            {
                "id": rid,
                "object": obj,
                "created": created,
                "model": model_name,
                "choices": [choice("".join(parts), reason, stream=False)],
                "usage": {**usage, "total_tokens": sum(usage.values())},
            }
        )

    @app.post("/v1/completions")
    async def completions(req: CompletionRequest) -> Any:
        ids = req.prompt if isinstance(req.prompt, list) else tokenizer.encode(req.prompt)
        return await complete(list(ids), req, default_max=16, chat=False)

    @app.post("/v1/chat/completions")
    async def chat_completions(req: ChatRequest) -> Any:
        text = tokenizer.apply_chat_template(
            [m.model_dump() for m in req.messages], add_generation_prompt=True, tokenize=False
        )
        ids = tokenizer.encode(text, add_special_tokens=False)
        return await complete(ids, req, default_max=max_len, chat=True)

    @app.get("/v1/models")
    async def models() -> dict:
        return {"object": "list", "data": [{"id": model_name, "object": "model"}]}

    @app.get("/health")
    async def health() -> dict:
        return {"status": "ok"}

    @app.exception_handler(RuntimeError)
    async def runtime_error(_: Request, exc: RuntimeError) -> JSONResponse:
        return JSONResponse({"error": {"message": str(exc), "type": "server_error"}}, 500)

    return app


def main() -> None:
    import uvicorn
    from transformers import AutoTokenizer

    from minillm.config import pick_device, resolve_model_dir
    from minillm.engine import Engine
    from minillm.scheduler import SchedulerConfig

    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--dtype", default="bfloat16")
    ap.add_argument("--kv-cache-gb", type=float, default=2.0)
    ap.add_argument("--max-num-seqs", type=int, default=64)
    ap.add_argument("--prefix-cache", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument(
        "--chunked-prefill",
        type=int,
        default=0,
        metavar="TOKENS",
        help="per-step token budget for chunked prefill (M8); 0 = off",
    )
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    args = ap.parse_args()

    engine = Engine.from_pretrained(
        args.model,
        pick_device(args.device),
        args.dtype,
        kv_cache_gb=args.kv_cache_gb,
        sched_cfg=SchedulerConfig(
            max_num_seqs=args.max_num_seqs,
            chunked_prefill=args.chunked_prefill > 0,
            max_num_batched_tokens=args.chunked_prefill or 512,
        ),
        enable_prefix_cache=args.prefix_cache,
    )
    logging.basicConfig(level=logging.INFO)
    tokenizer = AutoTokenizer.from_pretrained(resolve_model_dir(args.model))
    app = create_app(AsyncEngine(engine), tokenizer, args.model)
    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
