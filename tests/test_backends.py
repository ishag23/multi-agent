"""AnthropicBackend request shaping, tested against a fake client (no network, no key)."""
from types import SimpleNamespace as NS

import pytest

from mas.backends import AnthropicBackend


class FakeBadRequest(Exception):
    pass


def block(type_, **kw):
    b = NS(type=type_, **kw)
    b.model_dump = lambda mode=None, exclude_none=None, _kw=dict(type=type_, **kw): dict(_kw)
    return b


def fake_response():
    return NS(
        content=[block("thinking", thinking="", signature="s"), block("text", text="hi"),
                 block("tool_use", id="tu1", name="calculate", input={"expression": "1+1"})],
        stop_reason="tool_use", model="claude-opus-5-5",
        usage=NS(input_tokens=11, output_tokens=7, cache_read_input_tokens=3),
    )


class FakeClient:
    def __init__(self, beta_raises=False):
        self.calls = []
        self.beta_raises = beta_raises
        self.messages = NS(create=self._create("plain"))
        self.beta = NS(messages=NS(create=self._create("beta")))

    def _create(self, kind):
        def create(**kw):
            self.calls.append((kind, kw))
            if kind == "beta" and self.beta_raises:
                raise FakeBadRequest("no beta")
            return fake_response()
        return create


def backend(client, **kw):
    b = AnthropicBackend(client=client, **kw)
    b._anthropic = NS(BadRequestError=FakeBadRequest)
    return b


CALL = dict(role="planner", system="s", messages=[{"role": "user", "content": "q"}], tools=[],
            output_schema={"type": "object"}, effort="high", max_tokens=1000)


def test_request_shape_and_response_mapping():
    c = FakeClient()
    r = backend(c, use_fallbacks=False).complete(**CALL)
    kind, kw = c.calls[0]
    assert kind == "plain" and kw["model"] == "claude-opus-5-5"
    assert kw["output_config"] == {"effort": "high", "format": {"type": "json_schema", "schema": {"type": "object"}}}
    # Opus 5.5 rejects these, so they must never be sent
    for banned in ("temperature", "top_p", "top_k", "thinking", "tool_choice"):
        assert banned not in kw
    assert "tools" not in kw  # empty tools omitted
    assert r.text == "hi" and r.tool_calls[0].name == "calculate" and r.stop_reason == "tool_use"
    assert (r.usage.input_tokens, r.usage.output_tokens, r.usage.cache_read_tokens) == (11, 7, 3)
    assert r.content[0]["type"] == "thinking" and r.content[0]["signature"] == "s"  # kept for replay


def test_per_role_model_override_and_tools_passed():
    c = FakeClient()
    b = backend(c, models={"researcher": "claude-sonnet-5-5"}, use_fallbacks=False)
    b.complete(**{**CALL, "role": "researcher", "tools": [{"name": "t"}], "output_schema": None})
    kw = c.calls[0][1]
    assert kw["model"] == "claude-sonnet-5-5" and kw["tools"] == [{"name": "t"}]
    assert "format" not in kw["output_config"]


def test_fallbacks_use_beta_endpoint():
    c = FakeClient()
    backend(c, use_fallbacks=True).complete(**CALL)
    kind, kw = c.calls[0]
    assert kind == "beta" and kw["fallbacks"] == "default" and kw["betas"] == ["server-side-fallback-2026-07-01"]


def test_fallback_beta_rejected_degrades_once_to_plain_endpoint():
    c = FakeClient(beta_raises=True)
    b = backend(c, use_fallbacks=True)
    b.complete(**CALL)
    b.complete(**CALL)
    assert [k for k, _ in c.calls] == ["beta", "plain", "plain"]  # tried beta once, then stayed plain
    assert b.use_fallbacks is False
