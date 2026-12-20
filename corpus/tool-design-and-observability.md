# Tool design and observability

Agents are only as good as their tools. Ambiguous or overlapping tool descriptions send agents down the wrong path. Anthropic had a tool-testing agent exercise a flawed tool many times and rewrite its description to avoid the failures it observed.

Multi-agent systems are non-deterministic, so debugging requires full production tracing: every model call, tool call, result and error with timings. Trace decision patterns and interaction structure rather than conversation contents where privacy matters. Errors should return to the model as tool results so it can adapt, and long-running systems need checkpoints so a failure does not force a restart from scratch.
