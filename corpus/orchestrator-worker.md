# Orchestrator-worker pattern

A central lead agent breaks a task into subtasks, delegates them to worker agents, and synthesizes their results. Unlike plain parallelization, the subtasks are not fixed in advance: the orchestrator decides them at runtime from the specific input.

Anthropic's research system used a lead agent that spawned three to five subagents in parallel, each exploring a different facet of the question. Parallel workers also call several tools at once, which cuts wall-clock time substantially on broad queries.

The lead agent keeps the overall plan and the final synthesis; workers keep only their slice of context. This separation of context is a main reason the pattern outperforms a single agent on breadth-heavy work.
