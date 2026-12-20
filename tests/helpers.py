import copy
import json
from pathlib import Path

from mas.mock_backend import MockBackend
from mas.types import LLMResponse, ToolCall, Usage

CORPUS_DIR = Path(__file__).resolve().parent.parent / "corpus"


def text_resp(text: str, stop: str = "end_turn") -> LLMResponse:
    return LLMResponse(text, [], stop, Usage(10, 5), [{"type": "text", "text": text}])


def tool_resp(*calls: tuple[str, str, dict]) -> LLMResponse:
    tcs = [ToolCall(i, n, a) for i, n, a in calls]
    content = [{"type": "tool_use", "id": i, "name": n, "input": a} for i, n, a in calls]
    return LLMResponse("", tcs, "tool_use", Usage(10, 5), content)


class Scripted:
    """Backend that replays a list of responses and records every request it received."""

    def __init__(self, responses):
        self.responses = list(responses)
        self.requests = []

    def complete(self, **kw):
        self.requests.append(copy.deepcopy(kw))  # snapshot: the agent keeps mutating its message list
        r = self.responses.pop(0)
        return r(kw) if callable(r) else r


class Flaky:
    """Wraps MockBackend and injects failures for chosen roles/briefs."""

    def __init__(self, fail_if):
        self.inner, self.fail_if = MockBackend(), fail_if

    def complete(self, **kw):
        if self.fail_if(kw):
            raise RuntimeError("injected failure")
        return self.inner.complete(**kw)


def brief_id(kw) -> str | None:
    if kw["role"] != "researcher":
        return None
    return json.loads(kw["messages"][0]["content"])["id"]
