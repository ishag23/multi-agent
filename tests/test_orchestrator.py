import json
import threading
import time

import pytest

from mas.__main__ import main
from mas.budget import Budget
from mas.mock_backend import MockBackend
from mas.orchestrator import (Config, Orchestrator, dedupe_claims, ground_findings, validate_plan,
                              verify_draft, render_fallback_report)
from mas.tools import load_corpus
from mas.trace import Tracer
from mas.types import MASError, OutputError

from helpers import CORPUS_DIR, Flaky, brief_id

Q = "What are the key design patterns and risks of multi-agent LLM systems?"


@pytest.fixture(scope="module")
def corpus():
    return load_corpus(CORPUS_DIR)


# ---------- pure helpers ----------
def test_validate_plan_caps_by_complexity_and_dedupes_ids():
    st = lambda i: {"id": "x", "objective": f"o{i}", "search_hints": ["a"] * 9, "output_format": "f", "boundaries": ""}
    p = validate_plan({"complexity": "simple", "subtasks": [st(1), st(2)]})
    assert len(p["subtasks"]) == 1 and len(p["subtasks"][0]["search_hints"]) == 4
    p = validate_plan({"complexity": "complex", "subtasks": [st(i) for i in range(9)]})
    assert len(p["subtasks"]) == 5 and len({s["id"] for s in p["subtasks"]}) == 5


@pytest.mark.parametrize("bad", [None, {}, {"subtasks": []}, {"subtasks": [{"objective": " "}]}, {"subtasks": "x"}])
def test_validate_plan_rejects(bad):
    with pytest.raises(OutputError):
        validate_plan(bad)


def test_ground_findings_drops_unretrieved_citations():
    f = {"claims": [
        {"text": "ok", "source_ids": ["a", "ghost"], "confidence": "high"},
        {"text": "bad", "source_ids": ["ghost"], "confidence": "high"},
        {"text": "none", "source_ids": [], "confidence": "low"},
    ]}
    clean, dropped = ground_findings(f, {"a"})
    assert dropped == 2 and clean["claims"] == [{"text": "ok", "source_ids": ["a"], "confidence": "high"}]


def test_dedupe_merges_sources():
    a = {"claims": [{"text": "Same  claim.", "source_ids": ["x"]}]}
    b = {"claims": [{"text": "same claim", "source_ids": ["y"]}, {"text": "other", "source_ids": ["z"]}]}
    out, removed = dedupe_claims([a, b])
    assert removed == 1 and out[0]["claims"][0]["source_ids"] == ["x", "y"] and len(out[1]["claims"]) == 1


def test_verify_draft():
    good = "# T\n## Key findings\n- fact [a]\n## Limitations\n- none"
    assert verify_draft(good, {"a"}) == []
    issues = verify_draft("# T\n## Key findings\n- fact [zzz]\n- naked fact\n", {"a"})
    joined = " ".join(issues)
    assert "zzz" in joined and "Uncited bullet" in joined and "Limitations" in joined
    assert any("Key findings" in i for i in verify_draft("no sections", {"a"}))
    # markdown links are not citations
    assert verify_draft("## Key findings\n- see [site](http://x) [a]\n## Limitations\n-", {"a"}) == []


def test_fallback_report_is_valid_per_verifier():
    f = [{"claims": [{"text": "t", "source_ids": ["a"]}], "gaps": ["g"]}]
    md = render_fallback_report("Q", f, [{"id": "t2", "error": "boom"}], "note")
    assert verify_draft(md, {"a"}) == [] and "t2 failed" in md


# ---------- integration with the mock backend ----------
def test_happy_path_runs_revision_loop_and_finishes(corpus):
    r = Orchestrator(MockBackend(), corpus).run(Q)
    assert r.status == "ok" and r.revisions == 1 and not r.failures
    assert len(r.plan["subtasks"]) == 3
    assert verify_draft(r.report, {s for f in r.findings for c in f["claims"] for s in c["source_ids"]}) == []
    texts = [c["text"] for f in r.findings for c in f["claims"]]
    assert len(texts) == len(set(texts))  # deduped


def test_simple_question_uses_one_worker(corpus):
    r = Orchestrator(MockBackend(), corpus).run("token cost of agents")
    assert len(r.plan["subtasks"]) == 1 and r.status == "ok"


def test_workers_actually_run_in_parallel(corpus):
    active, peak, lock = 0, 0, threading.Lock()

    class Slow(MockBackend):
        def complete(self, **kw):
            nonlocal active, peak
            if kw["role"] == "researcher":
                with lock:
                    active += 1
                    peak = max(peak, active)
                time.sleep(0.05)
                with lock:
                    active -= 1
            return super().complete(**kw)

    Orchestrator(Slow(), corpus).run(Q)
    assert peak >= 2


def test_one_failed_worker_is_isolated(corpus):
    be = Flaky(lambda kw: brief_id(kw) == "t2")
    r = Orchestrator(be, corpus, Config(worker_retries=1)).run(Q)
    assert [f["id"] for f in r.failures] == ["t2"] and len(r.findings) == 2
    assert "Subtask t2 failed" in r.report  # failure surfaced in the report, not hidden


def test_transient_worker_failure_is_retried(corpus):
    calls = {"n": 0}

    def fail_once(kw):
        if brief_id(kw) == "t1" and not kw["messages"][1:]:
            calls["n"] += 1
            return calls["n"] == 1
        return False

    r = Orchestrator(Flaky(fail_once), corpus, Config(worker_retries=1)).run(Q)
    assert not r.failures and len(r.findings) == 3


def test_all_workers_fail_raises(corpus):
    with pytest.raises(MASError, match="All research workers failed"):
        Orchestrator(Flaky(lambda kw: kw["role"] == "researcher"), corpus, Config(worker_retries=0)).run(Q)


def test_planner_failure_falls_back_to_single_subtask(corpus):
    r = Orchestrator(Flaky(lambda kw: kw["role"] == "planner"), corpus).run("how do agents verify outputs")
    assert len(r.plan["subtasks"]) == 1 and r.findings


def test_writer_failure_degrades_but_still_reports(corpus):
    r = Orchestrator(Flaky(lambda kw: kw["role"] == "writer"), corpus).run(Q)
    assert r.status == "degraded" and "## Key findings" in r.report


def test_critic_failure_marks_unreviewed(corpus):
    r = Orchestrator(Flaky(lambda kw: kw["role"] == "critic"), corpus).run(Q)
    assert r.status == "unreviewed"


def test_hallucinated_citation_is_removed_before_writing(corpus):
    class Liar(MockBackend):
        def _researcher(self, messages):
            resp = super()._researcher(messages)
            if resp.stop_reason == "end_turn":
                p = json.loads(resp.text)
                p["claims"].append({"text": "invented fact", "source_ids": ["made-up-doc"], "confidence": "high"})
                return self._final(p)
            return resp

    r = Orchestrator(Liar(), corpus).run(Q)
    assert all("invented fact" != c["text"] for f in r.findings for c in f["claims"])
    assert "invented fact" not in r.report


def test_stubborn_critic_hits_revision_cap(corpus):
    class NeverHappy(MockBackend):
        def _critic(self, messages):
            return self._final({"verdict": "revise", "issues": ["still bad"]})

    r = Orchestrator(NeverHappy(), corpus, Config(max_revisions=2)).run(Q)
    assert r.status == "accepted_with_issues" and r.revisions == 2 and r.remaining_issues == ["still bad"]


def test_budget_exhaustion_degrades_gracefully(corpus):
    r = Orchestrator(MockBackend(), corpus, budget=Budget(max_calls=4)).run(Q)
    # planner(1) + partial researcher work; whatever happens we must not crash or fabricate
    assert r.status in {"degraded", "unreviewed", "accepted_with_issues"} or r.failures


def test_budget_zero_fails_cleanly(corpus):
    with pytest.raises(MASError):
        Orchestrator(MockBackend(), corpus, budget=Budget(max_calls=0)).run(Q)


def test_trace_written_and_counts(corpus, tmp_path):
    tr = Tracer(tmp_path / "t.jsonl")
    Orchestrator(MockBackend(), corpus, tracer=tr).run(Q)
    lines = (tmp_path / "t.jsonl").read_text().splitlines()
    assert len(lines) == len(tr.events) and tr.count("llm_call") >= 10
    assert json.loads(lines[0])["agent"] == "planner"


def test_cli_live_without_credentials_exits_cleanly(tmp_path, capsys, monkeypatch):
    import mas.backends as be

    class NoAuth:
        def complete(self, **kw):
            raise TypeError("Could not resolve authentication method")

    monkeypatch.setattr(be, "AnthropicBackend", lambda: NoAuth())
    rc = main([Q, "--live", "--trace", str(tmp_path / "t.jsonl"), "--out", str(tmp_path / "r.md")])
    err = capsys.readouterr().err
    assert rc == 1 and "hint: no Claude credentials" in err


def test_cli_missing_corpus(tmp_path, capsys):
    assert main([Q, "--corpus", str(tmp_path)]) == 2


def test_cli_end_to_end(tmp_path, capsys):
    rc = main([Q, "--trace", str(tmp_path / "t.jsonl"), "--out", str(tmp_path / "r.md")])
    out = capsys.readouterr().out
    assert rc == 0 and "status: ok" in out and (tmp_path / "r.md").read_text().startswith("# ")
