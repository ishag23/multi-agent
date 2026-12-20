# Evaluator-optimizer loop

One model call produces a response and another evaluates it, feeding critique back in a loop. The pattern works well when there are clear evaluation criteria and when iterative refinement measurably improves the result, for example translation nuance or multi-round search.

Bound the loop: cap the number of revisions and decide up front what happens if the reviewer is still unhappy at the cap (ship with a stated caveat, or fail). Cheap deterministic checks, such as verifying every citation exists, should run before the expensive model reviewer.
