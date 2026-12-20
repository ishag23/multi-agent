"""Thread-safe run budget. Multi-agent runs burn tokens quickly (Anthropic reports roughly
15x a normal chat), so every LLM call is charged against a hard cap *before* it is made."""
from __future__ import annotations

import threading

from .types import BudgetExceeded, Usage


class Budget:
    def __init__(self, max_tokens: int = 400_000, max_calls: int = 60):
        self.max_tokens = max_tokens
        self.max_calls = max_calls
        self.calls = 0
        self.usage = Usage()
        self._lock = threading.Lock()

    def reserve_call(self) -> None:
        with self._lock:
            if self.calls >= self.max_calls:
                raise BudgetExceeded(f"call budget exhausted ({self.max_calls})")
            if self.usage.total >= self.max_tokens:
                raise BudgetExceeded(f"token budget exhausted ({self.max_tokens})")
            self.calls += 1

    def record(self, usage: Usage) -> None:
        with self._lock:
            self.usage.add(usage)

    def snapshot(self) -> dict:
        with self._lock:
            return {
                "calls": self.calls,
                "input_tokens": self.usage.input_tokens,
                "output_tokens": self.usage.output_tokens,
                "cache_read_tokens": self.usage.cache_read_tokens,
                "max_tokens": self.max_tokens,
                "max_calls": self.max_calls,
            }
