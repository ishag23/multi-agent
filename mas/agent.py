"""A single agent = (system prompt, tools, budget) wrapped around a manual tool loop.

Why a manual loop (not the SDK tool runner): we need per-call budget accounting, tracing,
a hard cap on tool calls, and error-to-model feedback, all of which are one-liners here."""
from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field
from typing import Any

from .backends import LLMBackend
from .budget import Budget
from .tools import ToolError, ToolRegistry
from .trace import Tracer
from .types import AgentRefusal, BackendError, LLMResponse, MASError, MaxTurnsExceeded, OutputError


@dataclass
class AgentResult:
    text: str
    parsed: Any = None
    turns: int = 0
    tool_calls: int = 0
    messages: list[dict[str, Any]] = field(default_factory=list)


def parse_json(text: str) -> Any:
    """Parse model JSON; tolerate a markdown fence even though structured output shouldn't need it."""
    s = text.strip()
    m = re.match(r"^```(?:json)?\s*(.*?)\s*```$", s, re.S)
    if m:
        s = m.group(1)
    try:
        return json.loads(s)
    except json.JSONDecodeError as e:
        raise OutputError(f"Invalid JSON from model: {e.msg} at char {e.pos}") from e


class Agent:
    def __init__(
        self,
        name: str,
        role: str,
        system: str,
        backend: LLMBackend,
        budget: Budget,
        tracer: Tracer,
        tools: ToolRegistry | None = None,
        effort: str = "medium",
        max_turns: int = 8,
        max_tokens: int = 16000,
    ):
        self.name, self.role, self.system = name, role, system
        self.backend, self.budget, self.tracer = backend, budget, tracer
        self.tools = tools
        self.effort, self.max_turns, self.max_tokens = effort, max_turns, max_tokens

    def _call(self, messages: list[dict], schema: dict | None, turn: int) -> LLMResponse:
        self.budget.reserve_call()
        t0 = time.monotonic()
        try:
            resp = self.backend.complete(
                role=self.role,
                system=self.system,
                messages=messages,
                tools=self.tools.definitions() if self.tools else [],
                output_schema=schema,
                effort=self.effort,
                max_tokens=self.max_tokens,
            )
        except MASError:
            raise
        except Exception as e:  # SDK / network / anything else -> one catchable type
            self.tracer.log(self.name, "backend_error", error=f"{type(e).__name__}: {e}")
            raise BackendError(f"{self.name}: {type(e).__name__}: {e}") from e
        self.budget.record(resp.usage)
        self.tracer.log(
            self.name, "llm_call", turn=turn, stop_reason=resp.stop_reason, model=resp.model,
            input_tokens=resp.usage.input_tokens, output_tokens=resp.usage.output_tokens,
            seconds=round(time.monotonic() - t0, 3),
        )
        return resp

    def run(self, user_text: str, output_schema: dict | None = None) -> AgentResult:
        messages: list[dict[str, Any]] = [{"role": "user", "content": user_text}]
        tool_count = 0
        repaired = False

        for turn in range(self.max_turns):
            resp = self._call(messages, output_schema, turn)

            # Always branch on stop_reason before reading content.
            if resp.stop_reason == "refusal":
                raise AgentRefusal(f"{self.name}: model declined the request")
            if resp.stop_reason == "max_tokens":
                raise OutputError(f"{self.name}: response truncated at max_tokens")

            messages.append({"role": "assistant", "content": resp.content or resp.text})

            if resp.stop_reason == "pause_turn":  # server-side tool paused; just continue
                continue

            if resp.tool_calls:
                results = []
                for call in resp.tool_calls:  # ALL results go back in ONE user message
                    tool_count += 1
                    try:
                        if not self.tools:
                            raise ToolError("No tools are available to this agent")
                        out = self.tools.execute(call.name, call.input)
                        results.append({"type": "tool_result", "tool_use_id": call.id, "content": out})
                        self.tracer.log(self.name, "tool_call", tool=call.name, turn=turn)
                    except ToolError as e:
                        results.append(
                            {"type": "tool_result", "tool_use_id": call.id, "content": str(e), "is_error": True}
                        )
                        self.tracer.log(self.name, "tool_error", tool=call.name, error=str(e), turn=turn)
                messages.append({"role": "user", "content": results})
                continue

            # No tool calls: this is the final answer.
            if output_schema is None:
                return AgentResult(resp.text, None, turn + 1, tool_count, messages)
            try:
                parsed = parse_json(resp.text)
                return AgentResult(resp.text, parsed, turn + 1, tool_count, messages)
            except OutputError as e:
                if repaired:
                    raise
                repaired = True  # one repair attempt, then fail loudly
                self.tracer.log(self.name, "repair", error=str(e))
                messages.append({"role": "user", "content": f"{e}. Reply again with only the JSON object."})

        raise MaxTurnsExceeded(f"{self.name}: no final answer after {self.max_turns} turns")
