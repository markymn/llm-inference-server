"""Bridge between asyncio request handlers and the (blocking) engine loop.

The engine runs on one dedicated thread. Handlers never touch it directly:
  handler --(inbox: thread-safe queue)--> engine thread   commands: add / abort
  engine thread --(loop.call_soon_threadsafe)--> per-request asyncio.Queue   tokens
Between steps the engine thread drains the inbox, so new requests join the running batch
at the next iteration (continuous batching); with nothing to do it blocks on the inbox.
"""

from __future__ import annotations

import asyncio
import logging
import queue
import threading
import time
import uuid
from collections.abc import AsyncIterator
from dataclasses import dataclass

from minillm.engine import Engine
from minillm.sequence import SamplingParams

log = logging.getLogger(__name__)


@dataclass
class TokenEvent:
    token: int | None
    finished: bool
    finish_reason: str | None = None
    error: str | None = None


@dataclass
class _Stream:
    loop: asyncio.AbstractEventLoop
    queue: asyncio.Queue[TokenEvent]


class AsyncEngine:
    def __init__(self, engine: Engine) -> None:
        self.engine = engine
        self._inbox: queue.Queue[tuple] = queue.Queue()
        self._streams: dict[str, _Stream] = {}  # only touched on the engine thread
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, name="engine", daemon=True)

    def start(self) -> None:
        self._thread.start()

    def shutdown(self) -> None:
        self._stop.set()
        self._inbox.put(("noop",))
        self._thread.join(timeout=10)

    async def generate(
        self, prompt_ids: list[int], params: SamplingParams
    ) -> AsyncIterator[TokenEvent]:
        """Yield one event per generated token; the last has finished=True.

        If the consumer stops early (client disconnect, stop string), the request is
        aborted so its KV blocks are freed.
        """
        rid = f"cmpl-{uuid.uuid4().hex}"
        stream = _Stream(asyncio.get_running_loop(), asyncio.Queue())
        self._inbox.put(("add", rid, prompt_ids, params, stream))
        finished = False
        try:
            while not finished:
                event = await stream.queue.get()
                finished = event.finished
                yield event
        finally:
            if not finished:
                self._inbox.put(("abort", rid))

    # --- engine thread -----------------------------------------------------------------

    def _loop(self) -> None:
        last_log = time.monotonic()
        while not self._stop.is_set():
            if time.monotonic() - last_log > 10 and self.engine.has_work():
                log.info("engine: %s", self.engine.stats_line())  # incl. prefix hit rate
                last_log = time.monotonic()
            # Block for work only when idle; otherwise just drain what's arrived.
            block = not self.engine.has_work()
            try:
                self._handle(self._inbox.get(block=block))
                while True:
                    self._handle(self._inbox.get_nowait())
            except queue.Empty:
                pass
            if self.engine.has_work():
                self._step()

    def _handle(self, cmd: tuple) -> None:
        if cmd[0] == "add":
            _, rid, prompt_ids, params, stream = cmd
            self._streams[rid] = stream
            self.engine.add_request(prompt_ids, params, request_id=rid)
        elif cmd[0] == "abort":
            self.engine.abort(cmd[1])
            self._streams.pop(cmd[1], None)

    def _step(self) -> None:
        try:
            outputs = self.engine.step()
        except Exception as e:  # don't kill the server; fail the in-flight requests
            log.exception("engine step failed")
            for rid, stream in list(self._streams.items()):
                self.engine.abort(rid)
                self._send(stream, TokenEvent(None, True, "error", error=str(e)))
            self._streams.clear()
            return
        for out in outputs:
            target = self._streams.get(out.seq.request_id)
            if target is None:
                continue
            self._send(target, TokenEvent(out.token, out.finished, out.seq.finish_reason))
            if out.finished:
                del self._streams[out.seq.request_id]

    @staticmethod
    def _send(stream: _Stream, event: TokenEvent) -> None:
        stream.loop.call_soon_threadsafe(stream.queue.put_nowait, event)
