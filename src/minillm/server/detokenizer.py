"""Incremental detokenization with stop strings, for streaming.

Two things must never reach the client:
  * half a UTF-8 character (a multi-byte char can span tokens; decode shows U+FFFD), and
  * any part of a stop string (we can only know "...\\nUser" was a stop string once it is
    complete, so text that might be the start of one is held back).
"""

from __future__ import annotations

from typing import Protocol


class Decoder(Protocol):
    def decode(self, ids: list[int], skip_special_tokens: bool = ...) -> str: ...


class IncrementalDetokenizer:
    def __init__(self, tokenizer: Decoder, stop: list[str] | None = None) -> None:
        self.tokenizer = tokenizer
        self.stop = [s for s in (stop or []) if s]
        self.ids: list[int] = []
        self.text = ""  # decoded text up to the stop point (if any)
        self.sent = 0  # chars of self.text already emitted
        self.stopped = False

    def add(self, token: int) -> str:
        """Add one token; return newly safe-to-emit text. Sets .stopped on a stop string."""
        self.ids.append(token)
        text = self.tokenizer.decode(self.ids, skip_special_tokens=True)
        if text.endswith("�"):
            return ""  # incomplete multi-byte character; wait for the next token
        hit = self._find_stop(text)
        if hit is not None:
            self.text, self.stopped = text[:hit], True
            return self._emit(len(self.text))
        self.text = text
        return self._emit(len(text) - self._held_back(text))

    def flush(self) -> str:
        """Generation ended: release anything held back."""
        return self._emit(len(self.text))

    def _emit(self, end: int) -> str:
        delta = self.text[self.sent : end]
        self.sent = max(self.sent, end)
        return delta

    def _find_stop(self, text: str) -> int | None:
        # Only new text can complete a stop string (look back by the longest stop).
        start = max(0, self.sent - max((len(s) for s in self.stop), default=0))
        hits = [i for s in self.stop if (i := text.find(s, start)) != -1]
        return min(hits) if hits else None

    def _held_back(self, text: str) -> int:
        """Length of the longest suffix of text that is a proper prefix of a stop string."""
        best = 0
        for s in self.stop:
            for k in range(min(len(s) - 1, len(text)), best, -1):
                if text.endswith(s[:k]):
                    best = k
                    break
        return best
