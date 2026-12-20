# Multi-agent research system

Planner → parallel researchers (tool-using) → writer ⇄ critic. See [REPORT.md](REPORT.md) for the full design, challenges and lessons.

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python -m mas "What are the key design patterns and risks of multi-agent LLM systems?"   # offline mock
.venv/bin/python -m mas --live "your question"                                                    # Claude (ant auth login or ANTHROPIC_API_KEY)
.venv/bin/python -m pytest --cov=mas                                                              # tests
```

Outputs: `runs/report.md` (cited report) and `runs/trace.jsonl` (every call/tool/error). Put your own `.md` notes in `corpus/` or pass `--corpus DIR`.
