# token cost of agents

## Key findings
- Multi-agent runs consume far more tokens than ordinary chat: Anthropic reported roughly fifteen times as many tokens as a chat interaction, with single agents using about four times as many. [token-cost]
- Workflows orchestrate models and tools through predefined code paths; agents let the model direct its own process and tool use. [workflows-vs-agents]
- The authors argue that many failures come from system design rather than from raw model weakness or sloppy prompts, so they need structural fixes: clearer role and task specifications, better communication protocols… [failure-modes-mast]

## Limitations
- Based on a small curated note set; secondary-source figures are lower confidence.