import json

import pytest

from mas.agent import Agent, parse_json
from mas.budget import Budget
from mas.tools import load_corpus, make_research_tools
from mas.trace import Tracer
from mas.types import AgentRefusal, BudgetExceeded, MaxTurnsExceeded, OutputError

from helpers import CORPUS_DIR, Scripted, text_resp, tool_resp

SCHEMA = {"type": "object"}


def mk(backend, tools=None, **kw):
    return Agent("a", "researcher", "sys", backend, kw.pop("budget", Budget()), Tracer(), tools=tools, **kw)


def tools():
    return make_research_tools(load_corpus(CORPUS_DIR))


def test_plain_answer():
    r = mk(Scripted([text_resp("hello")])).run("hi")
    assert r.text == "hello" and r.turns == 1 and r.tool_calls == 0


def test_tool_loop_batches_results_in_one_user_message():
    be = Scripted([
        tool_resp(("t1", "calculate", {"expression": "2+2"}), ("t2", "search_docs", {"query": "token cost"})),
        text_resp("done"),
    ])
    r = mk(be, tools()).run("go")
    assert r.tool_calls == 2
    last_user = be.requests[1]["messages"][-1]
    assert last_user["role"] == "user" and [b["tool_use_id"] for b in last_user["content"]] == ["t1", "t2"]
    assert last_user["content"][0]["content"] == "4"


def test_tool_error_goes_back_to_model_not_raised():
    be = Scripted([tool_resp(("t1", "read_doc", {"doc_id": "missing"})), text_resp("recovered")])
    r = mk(be, tools()).run("go")
    assert r.text == "recovered"
    block = be.requests[1]["messages"][-1]["content"][0]
    assert block["is_error"] is True and "No document" in block["content"]


def test_assistant_content_replayed_verbatim_including_thinking():
    first = tool_resp(("t1", "calculate", {"expression": "1+1"}))
    first.content.insert(0, {"type": "thinking", "thinking": "", "signature": "sig123"})
    be = Scripted([first, text_resp("ok")])
    mk(be, tools()).run("go")
    replayed = be.requests[1]["messages"][1]["content"]
    assert replayed[0] == {"type": "thinking", "thinking": "", "signature": "sig123"}


def test_refusal_and_truncation_raise():
    with pytest.raises(AgentRefusal):
        mk(Scripted([text_resp("", "refusal")])).run("x")
    with pytest.raises(OutputError, match="truncated"):
        mk(Scripted([text_resp("{", "max_tokens")])).run("x", SCHEMA)


def test_max_turns():
    be = Scripted([tool_resp(("t", "calculate", {"expression": "1"}))] * 3)
    with pytest.raises(MaxTurnsExceeded):
        mk(be, tools(), max_turns=3).run("x")


def test_json_repair_once_then_fail():
    ok = Scripted([text_resp("not json"), text_resp('{"a": 1}')])
    assert mk(ok).run("x", SCHEMA).parsed == {"a": 1}
    assert "Reply again with only the JSON" in ok.requests[1]["messages"][-1]["content"]
    with pytest.raises(OutputError):
        mk(Scripted([text_resp("bad"), text_resp("still bad")])).run("x", SCHEMA)


def test_parse_json_fenced():
    assert parse_json('```json\n{"a": 2}\n```') == {"a": 2}


def test_budget_blocks_call_before_backend_is_hit():
    be = Scripted([text_resp("never")])
    with pytest.raises(BudgetExceeded):
        mk(be, budget=Budget(max_calls=0)).run("x")
    assert be.requests == []
