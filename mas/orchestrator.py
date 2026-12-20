"""Orchestrator: plan -> parallel research -> write -> verify/critique loop.

Patterns (from Anthropic's "Building effective agents" + multi-agent research write-up):
  orchestrator-workers  (planner fans out to researchers, subtasks decided at runtime)
  parallelization       (researchers run concurrently in threads; the work is I/O bound)
  evaluator-optimizer   (writer <-> critic loop, bounded)
plus guardrails the literature on MAS failures (MAST) points at: explicit specs, grounding checks,
independent verification, hard budgets, graceful degradation instead of all-or-nothing.
"""
from __future__ import annotations

import json
import re
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any

from . import prompts
from .agent import Agent
from .backends import LLMBackend
from .budget import Budget
from .schemas import FINDINGS_SCHEMA, PLAN_SCHEMA, REVIEW_SCHEMA
from .tools import Doc, make_research_tools
from .trace import Tracer
from .types import BudgetExceeded, MASError, OutputError

SUBTASK_CAP = {"simple": 1, "moderate": 3, "complex": 5}
CITE_RE = re.compile(r"\[([A-Za-z0-9_\-]+)\](?!\()")


@dataclass
class Config:
    max_workers: int = 5
    max_revisions: int = 2
    worker_retries: int = 1
    tool_calls_per_worker: int = 6
    efforts: dict[str, str] = field(
        default_factory=lambda: {"planner": "high", "researcher": "medium", "writer": "medium", "critic": "medium"}
    )


@dataclass
class RunResult:
    question: str
    report: str
    status: str  # ok | accepted_with_issues | unreviewed | degraded
    plan: dict[str, Any]
    findings: list[dict[str, Any]]
    failures: list[dict[str, str]]
    revisions: int
    remaining_issues: list[str]
    usage: dict[str, Any]


# ----------------------------- pure helpers (unit-tested) -----------------------------

def validate_plan(plan: Any) -> dict[str, Any]:
    """Enforce limits the JSON schema cannot: non-empty, capped by complexity, unique ids."""
    if not isinstance(plan, dict) or not isinstance(plan.get("subtasks"), list) or not plan["subtasks"]:
        raise OutputError("Plan has no subtasks")
    complexity = plan.get("complexity") if plan.get("complexity") in SUBTASK_CAP else "moderate"
    seen: set[str] = set()
    subtasks = []
    for i, st in enumerate(plan["subtasks"][: SUBTASK_CAP[complexity]], start=1):
        if not isinstance(st, dict) or not str(st.get("objective", "")).strip():
            continue
        sid = str(st.get("id") or f"t{i}")
        while sid in seen:
            sid += "_"
        seen.add(sid)
        subtasks.append({
            "id": sid,
            "objective": str(st["objective"]).strip(),
            "search_hints": [str(h) for h in st.get("search_hints", [])][:4],
            "output_format": str(st.get("output_format", "3-5 claims with source ids")),
            "boundaries": str(st.get("boundaries", "")),
        })
    if not subtasks:
        raise OutputError("Plan had no usable subtasks")
    return {"complexity": complexity, "subtasks": subtasks}


def ground_findings(findings: dict[str, Any], seen_doc_ids: set[str]) -> tuple[dict[str, Any], int]:
    """Drop claims that cite nothing the worker actually retrieved. Returns (clean, dropped_count)."""
    kept, dropped = [], 0
    for c in findings.get("claims", []):
        ids = [s for s in c.get("source_ids", []) if s in seen_doc_ids]
        if ids and str(c.get("text", "")).strip():
            kept.append({**c, "source_ids": ids})
        else:
            dropped += 1
    return {**findings, "claims": kept}, dropped


def dedupe_claims(findings: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], int]:
    """Parallel workers overlap despite boundaries. Keep the first copy of each claim (case/whitespace
    insensitive), merging source ids, so the writer never repeats a point."""
    seen: dict[str, dict[str, Any]] = {}
    removed = 0
    out = []
    for f in findings:
        claims = []
        for c in f.get("claims", []):
            key = re.sub(r"\W+", " ", c["text"].lower()).strip()
            if key in seen:
                removed += 1
                seen[key]["source_ids"] = sorted(set(seen[key]["source_ids"]) | set(c["source_ids"]))
            else:
                seen[key] = c
                claims.append(c)
        out.append({**f, "claims": claims})
    return out, removed


def _section(md: str, heading: str) -> str | None:
    m = re.search(rf"^##\s+{re.escape(heading)}\s*$(.*?)(?=^##\s|\Z)", md, re.S | re.M | re.I)
    return m.group(1) if m else None


def verify_draft(draft: str, allowed_ids: set[str]) -> list[str]:
    """Deterministic checks run BEFORE the (costly) LLM critic."""
    issues = []
    for cid in sorted(set(CITE_RE.findall(draft)) - allowed_ids):
        issues.append(f"Citation [{cid}] is not among the allowed source ids")
    key = _section(draft, "Key findings")
    if key is None:
        issues.append("Missing '## Key findings' section")
    else:
        for line in key.splitlines():
            if line.strip().startswith(("-", "*")) and not (set(CITE_RE.findall(line)) & allowed_ids):
                issues.append(f"Uncited bullet: {line.strip()[:80]}")
    if _section(draft, "Limitations") is None:
        issues.append("Missing '## Limitations' section")
    return issues


def render_fallback_report(question: str, findings: list[dict], failures: list[dict], note: str) -> str:
    """No-LLM report so a budget/outage failure still yields something useful."""
    lines = [f"# {question}", "", f"> {note}", "", "## Key findings"]
    for f in findings:
        for c in f.get("claims", []):
            lines.append(f"- {c['text']} [{', '.join(c['source_ids'])}]")
    gaps = [g for f in findings for g in f.get("gaps", [])] + [
        f"Subtask {x['id']} failed: {x['error']}" for x in failures
    ]
    if gaps:
        lines += ["", "## Gaps"] + [f"- {g}" for g in gaps]
    lines += ["", "## Limitations", "- Assembled without the writer/critic agents; findings are unsynthesized."]
    return "\n".join(lines)


# ----------------------------- orchestrator -----------------------------

class Orchestrator:
    def __init__(
        self,
        backend: LLMBackend,
        corpus: dict[str, Doc],
        config: Config | None = None,
        budget: Budget | None = None,
        tracer: Tracer | None = None,
    ):
        self.backend, self.corpus = backend, corpus
        self.cfg = config or Config()
        self.budget = budget or Budget()
        self.tracer = tracer or Tracer()

    def _agent(self, name: str, role: str, system: str, tools=None, max_turns: int = 8) -> Agent:
        return Agent(name, role, system, self.backend, self.budget, self.tracer, tools=tools,
                     effort=self.cfg.efforts.get(role, "medium"), max_turns=max_turns)

    # --- stages ---
    def plan(self, question: str) -> dict[str, Any]:
        try:
            res = self._agent("planner", "planner", prompts.PLANNER, max_turns=2).run(question, PLAN_SCHEMA)
            return validate_plan(res.parsed)
        except MASError as e:
            self.tracer.log("planner", "error", error=str(e), msg="falling back to single-subtask plan")
            return {"complexity": "simple", "subtasks": [{
                "id": "t1", "objective": question, "search_hints": [question],
                "output_format": "3-5 claims with source ids", "boundaries": "",
            }]}

    def _research(self, subtask: dict[str, Any]) -> tuple[dict[str, Any] | None, str | None]:
        err = None
        for attempt in range(self.cfg.worker_retries + 1):
            tools = make_research_tools(self.corpus, self.cfg.tool_calls_per_worker)
            agent = self._agent(f"researcher-{subtask['id']}", "researcher", prompts.RESEARCHER, tools=tools)
            try:
                res = agent.run(json.dumps(subtask), FINDINGS_SCHEMA)
                clean, dropped = ground_findings(res.parsed, tools.seen_doc_ids)
                if dropped:
                    self.tracer.log(agent.name, "grounding", msg=f"dropped {dropped} ungrounded claim(s)")
                clean["gaps"] = list(clean.get("gaps", [])) + (
                    [f"{dropped} claim(s) removed: cited sources not retrieved"] if dropped else []
                )
                return {"subtask_id": subtask["id"], "objective": subtask["objective"], **clean}, None
            except BudgetExceeded as e:
                return None, str(e)  # retrying cannot help
            except Exception as e:  # noqa: BLE001 - isolate worker failure from siblings
                err = f"{type(e).__name__}: {e}"
                self.tracer.log(agent.name, "error", error=err, attempt=attempt)
        return None, err

    def run(self, question: str) -> RunResult:
        plan = self.plan(question)
        self.tracer.log("orchestrator", "plan", msg=f"{len(plan['subtasks'])} subtask(s), {plan['complexity']}")

        with ThreadPoolExecutor(max_workers=min(self.cfg.max_workers, len(plan["subtasks"]))) as pool:
            outcomes = list(pool.map(self._research, plan["subtasks"]))
        findings = [f for f, _ in outcomes if f]
        failures = [{"id": st["id"], "error": e or "unknown"}
                    for st, (f, e) in zip(plan["subtasks"], outcomes) if not f]
        if not findings:
            raise MASError(f"All research workers failed: {failures}")

        findings, removed = dedupe_claims(findings)
        if removed:
            self.tracer.log("orchestrator", "dedupe", msg=f"merged {removed} duplicate claim(s)")
        allowed = {s for f in findings for c in f["claims"] for s in c["source_ids"]}
        payload = {"question": question, "findings": findings,
                   "failed_subtasks": failures, "allowed_source_ids": sorted(allowed)}

        def finish(report, status, revisions, issues):
            return RunResult(question, report, status, plan, findings, failures, revisions, issues,
                             self.budget.snapshot())

        try:
            draft = self._agent("writer", "writer", prompts.WRITER, max_turns=2).run(json.dumps(payload)).text
        except MASError as e:
            note = f"Degraded: writer unavailable ({e})"
            return finish(render_fallback_report(question, findings, failures, note), "degraded", 0, [note])

        issues: list[str] = []
        for rev in range(self.cfg.max_revisions + 1):
            issues = verify_draft(draft, allowed)
            if not issues:
                try:
                    review = self._agent("critic", "critic", prompts.CRITIC, max_turns=2).run(
                        json.dumps({"draft": draft, **payload}), REVIEW_SCHEMA)
                except MASError as e:
                    self.tracer.log("critic", "error", error=str(e))
                    return finish(draft, "unreviewed", rev, [f"critic unavailable: {e}"])
                if review.parsed.get("verdict") == "pass":
                    return finish(draft, "ok", rev, [])
                issues = [str(i) for i in review.parsed.get("issues", [])] or ["Reviewer requested changes"]
            if rev == self.cfg.max_revisions:
                break
            self.tracer.log("orchestrator", "revise", msg=f"round {rev + 1}: {len(issues)} issue(s)")
            try:
                draft = self._agent("writer", "writer", prompts.WRITER, max_turns=2).run(
                    json.dumps({**payload, "previous_draft": draft, "feedback": issues})).text
            except MASError as e:
                return finish(draft, "accepted_with_issues", rev, issues + [f"revision failed: {e}"])
        return finish(draft, "accepted_with_issues", self.cfg.max_revisions, issues)
