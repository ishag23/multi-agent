# Workflows versus agents

Workflows orchestrate models and tools through predefined code paths; agents let the model direct its own process and tool use. Workflows give predictability and consistency for well-defined tasks. Agents suit open-ended problems where the number of steps cannot be known ahead of time, at the price of higher cost and the risk of compounding errors.

Start with the simplest thing that works. A single well-prompted call with retrieval is often enough; add agentic structure only when it measurably improves results. Common workflow building blocks are prompt chaining, routing, parallelization, orchestrator-workers and evaluator-optimizer.
