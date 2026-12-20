import threading

import pytest

from mas.budget import Budget
from mas.tools import ToolError, load_corpus, make_research_tools, safe_eval
from mas.types import BudgetExceeded, Usage

from helpers import CORPUS_DIR


# ---- calculator safety ----
@pytest.mark.parametrize("expr,val", [("1+2*3", 7), ("2**10", 1024), ("-(4-6)", 2), ("sqrt(16)+max(1,2)", 6.0), ("7//2", 3)])
def test_safe_eval_ok(expr, val):
    assert safe_eval(expr) == val


@pytest.mark.parametrize("expr", [
    "__import__('os').system('echo hi')", "open('/etc/passwd')", "(1).__class__", "x+1",
    "2**1000", "'a'*5", "True+1", "lambda: 1", "1/0", "1+", "9" * 300,
])
def test_safe_eval_rejects(expr):
    with pytest.raises(ToolError):
        safe_eval(expr)


# ---- registry ----
@pytest.fixture(scope="module")
def corpus():
    return load_corpus(CORPUS_DIR)


def test_corpus_loads_titles(corpus):
    assert "orchestrator-worker" in corpus and corpus["orchestrator-worker"].title.startswith("Orchestrator")


def test_search_finds_and_records_seen(corpus):
    reg = make_research_tools(corpus)
    out = reg.execute("search_docs", {"query": "orchestrator workers subtasks"})
    assert "orchestrator-worker" in out
    assert "orchestrator-worker" in reg.seen_doc_ids


def test_search_empty_query_and_no_hits(corpus):
    reg = make_research_tools(corpus)
    with pytest.raises(ToolError):
        reg.execute("search_docs", {"query": "the of a"})
    assert reg.execute("search_docs", {"query": "zzzzqqq"}) == '{"results": []}'
    assert reg.seen_doc_ids == set()


def test_read_doc_unknown_and_known(corpus):
    reg = make_research_tools(corpus)
    with pytest.raises(ToolError, match="No document"):
        reg.execute("read_doc", {"doc_id": "nope"})
    assert "Anthropic" in reg.execute("read_doc", {"doc_id": "token-cost"})
    assert "token-cost" in reg.seen_doc_ids


def test_unknown_tool_bad_args_and_call_cap(corpus):
    reg = make_research_tools(corpus, max_calls=2)
    with pytest.raises(ToolError, match="Unknown tool"):
        reg.execute("rm_rf", {})
    with pytest.raises(ToolError, match="Bad arguments"):  # counts as call 1 (unknown tool did not)
        reg.execute("calculate", {"wrong": 1})
    assert reg.execute("calculate", {"expression": "1+1"}) == "2"  # call 2
    with pytest.raises(ToolError, match="budget"):
        reg.execute("calculate", {"expression": "1+1"})  # cap of 2 reached


def test_definitions_sorted_and_stable(corpus):
    names = [d["name"] for d in make_research_tools(corpus).definitions()]
    assert names == sorted(names)


# ---- budget ----
def test_budget_call_and_token_caps():
    b = Budget(max_tokens=100, max_calls=2)
    b.reserve_call()
    b.record(Usage(60, 50))
    with pytest.raises(BudgetExceeded, match="token"):
        b.reserve_call()
    b2 = Budget(max_tokens=10**9, max_calls=1)
    b2.reserve_call()
    with pytest.raises(BudgetExceeded, match="call"):
        b2.reserve_call()


def test_budget_thread_safe():
    b = Budget(max_tokens=10**9, max_calls=10**9)
    def work():
        for _ in range(500):
            b.reserve_call()
            b.record(Usage(1, 1))
    ts = [threading.Thread(target=work) for _ in range(8)]
    [t.start() for t in ts]
    [t.join() for t in ts]
    assert b.snapshot()["calls"] == 4000 and b.usage.total == 8000
