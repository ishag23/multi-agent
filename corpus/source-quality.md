# Source quality and grounding

Early research agents tended to pick SEO-optimized content farms over authoritative but lower-ranked sources. Adding explicit source-quality heuristics to worker prompts, and having human testers read real outputs, caught this.

Grounding rule: a claim is only as good as the document it cites. Require workers to cite only what they retrieved in the current session, and verify citations in code. Mark claims from secondary summaries as lower confidence; for instance, a reported forty percent task-time reduction from rewriting tool descriptions came from a secondary write-up, not the primary source.
