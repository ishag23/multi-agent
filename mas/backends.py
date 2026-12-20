"""LLM backends behind one tiny interface.

- AnthropicBackend: the real thing (Claude Messages API, manual tool loop lives in Agent).
- MockBackend (mock_backend.py): deterministic, offline, used for tests and key-less demos.
Agents never import the SDK; swapping backends changes nothing else.
"""
from __future__ import annotations

import os
from typing import Any, Protocol

from .types import LLMResponse, ToolCall, Usage

DEFAULT_MODEL = "claude-opus-5-5"


class LLMBackend(Protocol):
    def complete(
        self,
        *,
        role: str,
        system: str,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        output_schema: dict[str, Any] | None,
        effort: str,
        max_tokens: int,
    ) -> LLMResponse: ...


class AnthropicBackend:
    """Claude via the official SDK.

    Opus-5.5 notes baked in: thinking is always on (we omit the param), effort is the depth knob
    (default is `medium`, so we always set it per role), no temperature/top_p, no forced tool_choice,
    no assistant prefill. Structured output uses output_config.format (not the old output_format).
    """

    def __init__(self, models: dict[str, str] | None = None, use_fallbacks: bool = True, client: Any = None):
        import anthropic  # imported lazily so mock-only use needs no SDK

        self._anthropic = anthropic
        self.client = client or anthropic.Anthropic()  # ANTHROPIC_API_KEY or `ant auth login` profile
        self.models = models or {}
        self.default_model = os.environ.get("MAS_MODEL", DEFAULT_MODEL)
        self.use_fallbacks = use_fallbacks

    def complete(self, *, role, system, messages, tools, output_schema, effort, max_tokens) -> LLMResponse:
        params: dict[str, Any] = dict(
            model=self.models.get(role, self.default_model),
            max_tokens=max_tokens,
            system=system,
            messages=messages,
        )
        if tools:
            params["tools"] = tools
        oc: dict[str, Any] = {"effort": effort}
        if output_schema:
            oc["format"] = {"type": "json_schema", "schema": output_schema}
        params["output_config"] = oc

        resp = self._create(params)

        text = "".join(b.text for b in resp.content if b.type == "text")
        calls = [ToolCall(b.id, b.name, dict(b.input)) for b in resp.content if b.type == "tool_use"]
        u = resp.usage
        usage = Usage(
            input_tokens=getattr(u, "input_tokens", 0) or 0,
            output_tokens=getattr(u, "output_tokens", 0) or 0,
            cache_read_tokens=getattr(u, "cache_read_input_tokens", 0) or 0,
        )
        return LLMResponse(
            text=text,
            tool_calls=calls,
            stop_reason=resp.stop_reason or "end_turn",
            usage=usage,
            content=[b.model_dump(mode="json", exclude_none=True) for b in resp.content],
            model=getattr(resp, "model", ""),
        )

    def _create(self, params: dict[str, Any]):
        if self.use_fallbacks:
            try:
                # Server-side refusal fallback: if a safety classifier declines, the API re-runs the
                # request on a fallback model inside the same call.
                return self.client.beta.messages.create(
                    betas=["server-side-fallback-2026-07-01"], fallbacks="default", **params
                )
            except self._anthropic.BadRequestError:
                # Beta not available for this account/platform: degrade to the plain endpoint once.
                self.use_fallbacks = False
        return self.client.messages.create(**params)
