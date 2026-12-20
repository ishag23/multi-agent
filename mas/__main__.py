"""CLI:  python -m mas "your question" [--live]"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .budget import Budget
from .orchestrator import Config, Orchestrator
from .tools import load_corpus
from .trace import Tracer
from .types import MASError

ROOT = Path(__file__).resolve().parent.parent


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="mas", description="Multi-agent research system")
    ap.add_argument("question")
    ap.add_argument("--live", action="store_true", help="use Claude (needs credentials); default is the offline mock")
    ap.add_argument("--corpus", default=str(ROOT / "corpus"))
    ap.add_argument("--trace", default=str(ROOT / "runs" / "trace.jsonl"))
    ap.add_argument("--out", default=str(ROOT / "runs" / "report.md"))
    ap.add_argument("--max-tokens", type=int, default=400_000, help="hard token budget for the whole run")
    ap.add_argument("-v", "--verbose", action="store_true", help="echo trace events")
    args = ap.parse_args(argv)

    corpus = load_corpus(args.corpus)
    if not corpus:
        print(f"No .md documents found in {args.corpus}", file=sys.stderr)
        return 2

    if args.live:
        from .backends import AnthropicBackend
        backend = AnthropicBackend()
    else:
        from .mock_backend import MockBackend
        backend = MockBackend()
        print("[mock mode] offline deterministic agents - pass --live to use Claude\n")

    orch = Orchestrator(backend, corpus, Config(), Budget(max_tokens=args.max_tokens),
                        Tracer(args.trace, echo=args.verbose))
    try:
        result = orch.run(args.question)
    except MASError as e:
        print(f"error: {e}", file=sys.stderr)
        if "authentication" in str(e).lower() or "api_key" in str(e):
            print("hint: no Claude credentials found. Run `ant auth login` or set ANTHROPIC_API_KEY, "
                  "or drop --live to use the offline mock.", file=sys.stderr)
        return 1

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(result.report)
    print(result.report)
    print("\n" + "-" * 60)
    print(f"status: {result.status} | revisions: {result.revisions} | "
          f"subtasks: {len(result.plan['subtasks'])} | failed: {len(result.failures)}")
    u = result.usage
    print(f"llm calls: {u['calls']} | tokens in/out: {u['input_tokens']}/{u['output_tokens']}")
    if result.remaining_issues:
        print("open issues:", *result.remaining_issues, sep="\n  - ")
    print(f"report: {args.out}\ntrace:  {args.trace}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
