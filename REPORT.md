# Multi-agent research system: build report

## 1. What was built

A Python multi-agent system that takes a research question and returns a cited markdown report.

```
question
   │
   ▼
Planner ──► plan: 1–5 subtasks (count scaled to difficulty, capped in code)
   │
   ▼  fan-out (threads, up to 5 at once)
Researcher ×N  ── tools: search_docs, read_doc, calculate ──► findings (claims + source ids)
   │
   ▼  code: grounding check (drop claims citing unseen docs) → dedupe across workers
Writer ──► draft ──► code verifier (citations/sections) ──► Critic (LLM) ──► pass / revise (max 2 rounds)
   │
   ▼
report.md  +  trace.jsonl  +  token/call usage
```

Layout (`/Users/isha/Desktop/projects/multi-agent-research`):

| File | Role |
|---|---|
| `mas/orchestrator.py` | pipeline, fan-out, grounding, dedupe, verifier, revision loop, graceful degradation |
| `mas/agent.py` | one agent = system prompt + tools + manual tool loop (budget, tracing, repair, refusal handling) |
| `mas/backends.py` | `AnthropicBackend` (Claude Messages API). Default model `claude-opus-5-5`, per-role override |
| `mas/mock_backend.py` | deterministic offline agents so the whole system runs/tests with no API key |
| `mas/tools.py` | tool registry, keyword search over local notes, AST-based safe calculator |
| `mas/budget.py`, `trace.py` | thread-safe token/call cap; JSONL tracer |
| `corpus/` | 9 research notes (the knowledge base the agents search) |
| `tests/` | 64 tests, 98% line coverage |

Run: `.venv/bin/python -m mas "your question"` (mock) or add `--live` (Claude; needs `ant auth login` or `ANTHROPIC_API_KEY`). Tests: `.venv/bin/python -m pytest --cov=mas`.

## 2. External references used

- Anthropic, *How we built our multi-agent research system* — orchestrator-worker, delegation briefs, effort scaling, token cost (~15× chat; token usage explained ~80% of quality variance), parallel subagents, source-quality heuristics, tracing.
- Anthropic, *Building effective agents* — workflows vs agents; routing, parallelization, orchestrator-workers, evaluator-optimizer.
- Cemri et al. (Berkeley), *Why Do Multi-Agent LLM Systems Fail?* (MAST) — 14 failure modes in 3 groups: specification, inter-agent misalignment, verification. Argument: failures are mostly system-design problems.
- The Claude API skill's docs for current API shapes (Opus 5.5 constraints, structured outputs, tool loop rules).

Each reference maps to a concrete mechanism (section 3). Caveat: I read search-result summaries of these sources, not the full pages, so some details (e.g. the reported 40% tool-description speed-up) are marked in the corpus as secondary-source.

## 3. Design decisions, each traced to a reason

| Decision | Why |
|---|---|
| Orchestrator-workers, not a free-form agent swarm | Subtasks depend on the question, so the plan is produced at runtime; the pipeline itself is fixed code (predictable, testable) |
| Structured delegation brief (objective, hints, output format, boundaries) | Anthropic found terse briefs cause duplicated/misread work; MAST's "specification" failures |
| Subtask count scaled by complexity and **capped in code** (1/3/5) | Effort-scaling rule from the write-up; models can't be trusted to respect numeric limits (and structured-output schemas can't express them) |
| Parallel workers in threads | Work is network-bound; wall time ≈ slowest worker |
| Grounding check in code | A worker's claim survives only if it cites a document that worker's tools actually returned. Cheap, deterministic anti-hallucination |
| Deterministic verifier *before* LLM critic | Missing citations/sections are free to detect; save the model call for semantic review |
| Bounded evaluator-optimizer loop (2 revisions) | Unbounded critique loops burn tokens; at the cap we ship with `accepted_with_issues` and list the open issues |
| Hard `Budget` (tokens + calls) checked before each call | Multi-agent runs are token-hungry; a runaway loop must be impossible |
| Failure isolation + retry + degraded modes | One worker failing shouldn't kill the run; writer/critic/planner failure each has a defined fallback |
| Tool errors returned as `is_error` results | Lets the model adapt (re-query) instead of crashing the loop |
| Per-call tool cap per worker | Prevents endless searching; final message tells the model to wrap up |
| Manual tool loop, not the SDK tool runner | Needed per-call budget, tracing, caps, and error handling in one place |
| Backend interface with a mock | Offline demo + deterministic tests of orchestration logic |

Claude-specific details applied for `claude-opus-5-5`: thinking is always on so the `thinking` param is omitted; `output_config.effort` set explicitly per role (planner `high`, others `medium`, because the model's default is `medium`); no `temperature`/`top_p`; no forced `tool_choice`; structured output via `output_config.format`; thinking blocks replayed unchanged in the tool loop; `stop_reason` checked (`refusal`, `max_tokens`, `pause_turn`) before reading content; server-side refusal fallback requested with graceful degrade if the beta is rejected.

## 4. Challenges and how they were handled

1. **Vague requirement.** "Build a multi-agent system" named no domain. I chose research-and-report: it exercises every classic pattern (decompose, parallel work, tools, synthesis, review) and has a checkable output (citations). The pipeline is domain-agnostic; swap prompts, tools and corpus.
2. **No API key on this machine.** A live Claude run was impossible. Solution: a backend abstraction plus a deterministic mock. Consequence: the *system* is verified, the *model quality* is not (section 6).
3. **Parallel workers produced duplicate claims** (first demo run showed one note cited three times). Boundaries in briefs reduce but don't eliminate overlap, so a code-level dedupe/merge step was added. This is an instance of MAST's coordination failures: you can't prompt your way out of all of them.
4. **Third-party exceptions escaping the design.** Tests showed that a non-`MASError` exception (network/SDK error) from the planner, writer or critic would crash the run instead of degrading it. Fixed by wrapping every backend failure in `BackendError` in the agent layer.
5. **Test-harness aliasing.** My scripted backend stored a reference to the agent's message list, which the agent kept mutating, so assertions saw future state. Fixed with deep-copy snapshots. (The same hazard applies to real request logging.)
6. **Model constraints that changed.** Several things one would reflexively write (`temperature`, forced `tool_choice`, prefill, `budget_tokens`, `output_format`) are rejected or deprecated on current models; the schema subset for structured output also can't carry min/max limits. Handled by following the current docs and enforcing limits in code.
7. **Ugly failure mode with missing credentials.** `--live` without auth produced a raw traceback with the cause buried (the planner silently fell back, then every worker failed). Fixed with a clean error + hint and a test.
8. **Honesty about the mock.** The mock's first-sentence extraction truncated mid-word and produced context-free fragments ("Start with the simplest thing that works."). Truncation was fixed; the fragments are a limitation of a non-LLM stand-in and are the thing live mode should improve.

## 5. What I learned

- **Most multi-agent reliability work is plain engineering around the models**: budgets, validation, bounded loops, isolation, tracing. The models are the least deterministic part, so everything around them should be maximally deterministic.
- **Verify in code what can be verified in code.** Citation grounding, section checks, plan limits and dedupe were all cheaper and more reliable as code than as prompts or an LLM judge. The LLM critic is reserved for what only a model can judge.
- **Specification is a first-class concern.** Structured briefs with boundaries, explicit output schemas, and effort-scaling rules prevent the failures that later look like "the agents misbehaved".
- **Design for partial failure.** Every stage has a defined degraded outcome; the run's `status` tells the reader how much to trust the result (`ok`, `accepted_with_issues`, `unreviewed`, `degraded`).
- **Cost is the design constraint.** Multi-agent costs far more tokens than a single call; use it only when the task's value justifies it, scale workers to difficulty, and cap everything.
- **Tests find real design bugs, not just typos** (the exception-wrapping bug, the dedupe need). Writing failure-injection tests (`Flaky`, `Liar`, `NeverHappy` backends) was the highest-value testing.
- **Abstract the model early.** The backend seam made offline development, deterministic tests and (later) model-per-role swaps trivial.

## 6. Verified vs not verified

Verified: 64 passing tests (98% line coverage) covering tool safety (calculator rejects code injection), budgets (including under threads), the agent loop (tool batching, error-as-result, thinking-block replay, refusal/truncation, JSON repair, turn cap), orchestration (real parallelism, worker isolation, retry, planner/writer/critic degradation, hallucinated-citation removal, revision cap, CLI), and the exact request shape sent to the Anthropic client (via a fake client).

**Not verified:** any live call to Claude. The `AnthropicBackend` is tested only against a fake client; the SDK signature was checked (`output_config`, `fallbacks`, `thinking` accepted), but real-API behavior, output quality, cost and latency are untested. The server-side `fallbacks` beta request shape is unverified live (it degrades to the plain endpoint on a 400, but that path is only tested with a fake error). The corpus is small and keyword search is crude; the mock's answers demonstrate plumbing, not intelligence. One test (`test_budget_exhaustion_degrades_gracefully`) asserts loosely.

## 7. Suggested next steps

1. Run once live (`ant auth login`, then `--live`) and read `runs/trace.jsonl`; expect to tune prompts.
2. Build a small eval set (questions + expected sources) before tuning; measure quality per token.
3. Try a cheaper model for researchers via `AnthropicBackend(models={"researcher": "claude-sonnet-5-5"})`; keep the lead on Opus (Anthropic's reference setup did this). Measure before adopting.
4. Replace keyword search with embeddings or the server-side web search tool for real research.
5. Add checkpointing so a failed run can resume rather than restart; add prompt caching on the stable system prompts.
