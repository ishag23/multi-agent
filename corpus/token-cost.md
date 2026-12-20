# Token cost of multi-agent systems

Multi-agent runs consume far more tokens than ordinary chat: Anthropic reported roughly fifteen times as many tokens as a chat interaction, with single agents using about four times as many. In their analysis token usage alone explained about eighty percent of the variance in research quality, which means much of the gain comes from spending more compute on the problem.

Consequence: multi-agent designs only pay off for high-value tasks. Put hard budgets on tokens and calls, scale worker count to query difficulty, and use cheaper models for narrow, reading-heavy worker tasks where quality holds.
