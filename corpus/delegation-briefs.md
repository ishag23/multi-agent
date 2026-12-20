# Writing delegation briefs for subagents

Terse instructions such as "research the topic" caused subagents to misread the task, duplicate each other's searches, or leave gaps. Each subagent needs an objective, an output format, guidance on which tools and sources to use, and clear task boundaries.

Boundaries matter most for parallel workers: without them two workers will happily cover the same ground while a third aspect goes unexplored.

Effort should scale with the query. Simple fact-finding needs one worker and a handful of tool calls; complex research may need many workers. Encoding explicit scaling rules in the lead prompt stopped the lead from over-spending on easy questions.
