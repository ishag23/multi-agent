"""Shared data types. Messages use the Anthropic content-block dict shape internally,
so the real backend needs no translation and the mock backend can inspect them."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class ToolCall:
    id: str
    name: str
    input: dict[str, Any]


@dataclass
class Usage:
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0

    @property
    def total(self) -> int:
        return self.input_tokens + self.output_tokens

    def add(self, other: "Usage") -> None:
        self.input_tokens += other.input_tokens
        self.output_tokens += other.output_tokens
        self.cache_read_tokens += other.cache_read_tokens


@dataclass
class LLMResponse:
    text: str
    tool_calls: list[ToolCall]
    stop_reason: str  # end_turn | tool_use | max_tokens | refusal | pause_turn | ...
    usage: Usage
    # Full assistant content blocks, replayed verbatim into history on the next turn
    # (thinking blocks must be passed back unchanged during a tool loop).
    content: list[dict[str, Any]] = field(default_factory=list)
    model: str = ""


class MASError(Exception):
    """Base class for all errors raised by this package."""


class BackendError(MASError):
    """The LLM backend failed (network, API error, SDK exception). Wrapped so the orchestrator can
    degrade gracefully instead of crashing on an arbitrary third-party exception type."""


class BudgetExceeded(MASError):
    pass


class AgentRefusal(MASError):
    pass


class MaxTurnsExceeded(MASError):
    pass


class OutputError(MASError):
    """Model output could not be parsed / validated."""
