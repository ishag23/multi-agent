"""Deterministic offline backend that imitates each agent role.

It is NOT intelligent: it exists so the *system* (parallel fan-out, tool loop, grounding checks,
revision loop, budgets, tracing) can be run and tested without an API key or network.
Roles are told apart by the `role` argument, exactly like the real backend routes models."""
from __future__ import annotations

import json
import re
from typing import Any

from .tools import tokenize
from .types import LLMResponse, ToolCall, Usage

ASPECTS = [
    ("core architecture patterns orchestrator workers", "Identify the core architecture patterns relevant to"),
    ("failure modes verification misalignment", "Identify known failure modes and risks for"),
    ("cost tokens parallel evaluation performance", "Identify cost, performance and evaluation considerations for"),
]


def _usage(system: str, messages: list, out: str) -> Usage:
    return Usage(input_tokens=(len(system) + len(json.dumps(messages, default=str))) // 4,
                 output_tokens=max(1, len(out) // 4))


def _first_user_text(messages: list) -> str:
    c = messages[0]["content"]
    return c if isinstance(c, str) else json.dumps(c)


def _tool_results(messages: list) -> list[str]:
    out = []
    for m in messages:
        if m["role"] == "user" and isinstance(m["content"], list):
            out += [b["content"] for b in m["content"] if b.get("type") == "tool_result" and not b.get("is_error")]
    return out


def _first_sentence(text: str, limit: int = 220) -> str:
    text = re.sub(r"\s+", " ", text).strip()
    m = re.match(r"(.+?[.!?])(\s|$)", text)
    s = m.group(1) if m else text
    if len(s) > limit:  # cut on a word boundary, never mid-word
        s = s[:limit].rsplit(" ", 1)[0].rstrip(",;:") + "…"
    return s


class MockBackend:
    def complete(self, *, role, system, messages, tools, output_schema, effort, max_tokens) -> LLMResponse:
        handler = getattr(self, f"_{role}", None)
        if handler is None:
            raise ValueError(f"MockBackend has no role '{role}'")
        resp = handler(messages)
        resp.usage = _usage(system, messages, resp.text or json.dumps(resp.content))
        resp.model = "mock"
        return resp

    @staticmethod
    def _final(obj_or_text: Any) -> LLMResponse:
        text = obj_or_text if isinstance(obj_or_text, str) else json.dumps(obj_or_text)
        return LLMResponse(text, [], "end_turn", Usage(), [{"type": "text", "text": text}])

    @staticmethod
    def _tool(call_id: str, name: str, args: dict) -> LLMResponse:
        return LLMResponse("", [ToolCall(call_id, name, args)], "tool_use", Usage(),
                           [{"type": "tool_use", "id": call_id, "name": name, "input": args}])

    # ---- roles ----
    def _planner(self, messages) -> LLMResponse:
        q = _first_user_text(messages)
        kws = " ".join(tokenize(q)[:4])
        if len(q.split()) < 6:
            subs = [{"id": "t1", "objective": q, "search_hints": [kws or q], "output_format": "3 claims with source ids",
                     "boundaries": "stay on topic"}]
            return self._final({"complexity": "simple", "subtasks": subs})
        subs = [{"id": f"t{i}", "objective": f"{lead}: {q}", "search_hints": [terms, kws],
                 "output_format": "3-4 claims with source ids", "boundaries": "do not cover the other subtasks' aspects"}
                for i, (terms, lead) in enumerate(ASPECTS, 1)]
        return self._final({"complexity": "moderate", "subtasks": subs})

    def _researcher(self, messages) -> LLMResponse:
        brief = json.loads(_first_user_text(messages))
        results = _tool_results(messages)
        n = len(results)
        if n == 0:
            return self._tool("toolu_mock_0", "search_docs", {"query": " ".join(brief["search_hints"][:2]) or brief["objective"]})
        if n == 1:
            hits = json.loads(results[0]).get("results", [])
            if hits:
                return self._tool("toolu_mock_1", "read_doc", {"doc_id": hits[0]["doc_id"]})
        claims, seen = [], set()
        for r in results:
            try:
                for h in json.loads(r).get("results", []):
                    if h["doc_id"] not in seen and len(claims) < 4:
                        seen.add(h["doc_id"])
                        claims.append({"text": _first_sentence(h["snippet"]), "source_ids": [h["doc_id"]],
                                       "confidence": "medium"})
            except (json.JSONDecodeError, KeyError):
                continue  # read_doc output is plain text
        gaps = [] if claims else ["No matching notes found"]
        return self._final({"summary": f"{len(claims)} claim(s) for: {brief['objective'][:80]}", "claims": claims, "gaps": gaps})

    def _writer(self, messages) -> LLMResponse:
        p = json.loads(_first_user_text(messages))
        lines = [f"# {p['question']}", "", "## Key findings"]
        for f in p["findings"]:
            for c in f["claims"]:
                lines.append(f"- {c['text']} [{', '.join(c['source_ids'])}]")
        gaps = [g for f in p["findings"] for g in f.get("gaps", [])] + [
            f"Subtask {x['id']} failed" for x in p.get("failed_subtasks", [])]
        if gaps:
            lines += ["", "## Gaps"] + [f"- {g}" for g in gaps]
        # Deliberately only addresses Limitations once a reviewer has asked: exercises the revision loop.
        if p.get("feedback"):
            lines += ["", "## Limitations",
                      "- Based on a small curated note set; secondary-source figures are lower confidence."]
        return self._final("\n".join(lines))

    def _critic(self, messages) -> LLMResponse:
        p = json.loads(_first_user_text(messages))
        known = [c["text"] for f in p["findings"] for c in f["claims"]]
        issues = []
        key = re.search(r"## Key findings(.*?)(?=\n## |\Z)", p["draft"], re.S)
        for line in (key.group(1) if key else "").splitlines():
            if line.strip().startswith("-"):
                body = re.sub(r"\s*\[[^\]]+\]\s*$", "", line.strip()[1:]).strip()
                if not any(body == k for k in known):
                    issues.append(f"Bullet not supported by findings: {body[:60]}")
        return self._final({"verdict": "revise" if issues else "pass", "issues": issues})
