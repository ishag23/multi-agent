"""Tool registry plus the tools the researchers use.

Design notes
- Each worker gets its *own* registry instance, so we can record exactly which documents that
  worker saw. The orchestrator later rejects any claim citing a document the worker never read
  (a code-enforced grounding check, cheaper and more reliable than asking a model to police it).
- Tool errors never raise into the agent loop; they come back as is_error tool results so the
  model can recover (try another query, give up gracefully).
"""
from __future__ import annotations

import ast
import json
import math
import operator
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

TOKEN_RE = re.compile(r"[a-z0-9]+")
STOPWORDS = frozenset(
    "a an the of to in on for and or is are was were be by with as at from that this it its how what why "
    "which do does can should".split()
)


def tokenize(text: str) -> list[str]:
    return [t for t in TOKEN_RE.findall(text.lower()) if t not in STOPWORDS and len(t) > 1]


@dataclass
class Tool:
    name: str
    description: str
    input_schema: dict[str, Any]
    fn: Callable[..., str]


class ToolError(Exception):
    pass


class ToolRegistry:
    def __init__(self, max_calls: int = 8):
        self._tools: dict[str, Tool] = {}
        self.max_calls = max_calls
        self.calls = 0
        self.seen_doc_ids: set[str] = set()

    def register(self, tool: Tool) -> None:
        self._tools[tool.name] = tool

    def definitions(self) -> list[dict[str, Any]]:
        # Sorted for a deterministic prefix (keeps prompt caching effective).
        return [
            {"name": t.name, "description": t.description, "input_schema": t.input_schema}
            for t in sorted(self._tools.values(), key=lambda t: t.name)
        ]

    def execute(self, name: str, tool_input: dict[str, Any]) -> str:
        """Run a tool. Raises ToolError with a model-readable message on any failure."""
        if name not in self._tools:
            raise ToolError(f"Unknown tool '{name}'. Available: {sorted(self._tools)}")
        if self.calls >= self.max_calls:
            raise ToolError(
                "Tool-call budget for this task is used up. Stop searching and answer with what you have, "
                "listing anything unresolved under gaps."
            )
        self.calls += 1
        try:
            return self._tools[name].fn(**tool_input)
        except ToolError:
            raise
        except TypeError as e:
            raise ToolError(f"Bad arguments for {name}: {e}") from e
        except Exception as e:  # noqa: BLE001 - tool failures must not crash the agent loop
            raise ToolError(f"{name} failed: {type(e).__name__}: {e}") from e


# ----------------------------- safe calculator -----------------------------

_OPS = {
    ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv,
    ast.Pow: operator.pow, ast.Mod: operator.mod, ast.FloorDiv: operator.floordiv,
    ast.USub: operator.neg, ast.UAdd: operator.pos,
}
_FUNCS = {"sqrt": math.sqrt, "log": math.log, "abs": abs, "round": round, "min": min, "max": max}


def safe_eval(expr: str) -> float:
    """Evaluate arithmetic without eval(). Only numbers, + - * / ** % //, and a few functions."""
    if len(expr) > 200:
        raise ToolError("Expression too long")

    def ev(node: ast.AST) -> float:
        if isinstance(node, ast.Expression):
            return ev(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
            return node.value
        if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
            left, right = ev(node.left), ev(node.right)
            if isinstance(node.op, ast.Pow) and abs(right) > 100:
                raise ToolError("Exponent too large")
            return _OPS[type(node.op)](left, right)
        if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
            return _OPS[type(node.op)](ev(node.operand))
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in _FUNCS and not node.keywords:
            return _FUNCS[node.func.id](*[ev(a) for a in node.args])
        raise ToolError("Unsupported expression; only arithmetic is allowed")

    try:
        return ev(ast.parse(expr.strip(), mode="eval"))
    except ZeroDivisionError as e:
        raise ToolError("Division by zero") from e
    except SyntaxError as e:
        raise ToolError(f"Syntax error: {e.msg}") from e


# ----------------------------- document corpus -----------------------------

@dataclass
class Doc:
    doc_id: str
    title: str
    text: str


def load_corpus(directory: str | Path) -> dict[str, Doc]:
    docs: dict[str, Doc] = {}
    for path in sorted(Path(directory).glob("*.md")):
        raw = path.read_text()
        title = path.stem
        m = re.match(r"^# (.+)\n", raw)
        if m:
            title = m.group(1).strip()
        docs[path.stem] = Doc(path.stem, title, raw)
    return docs


def _paragraphs(text: str) -> list[str]:
    return [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip() and not p.startswith("#")]


def make_research_tools(corpus: dict[str, Doc], max_calls: int = 8) -> ToolRegistry:
    reg = ToolRegistry(max_calls=max_calls)

    def search_docs(query: str, k: int = 3) -> str:
        q = set(tokenize(query))
        if not q:
            raise ToolError("Query has no searchable terms")
        k = max(1, min(int(k), 5))
        scored = []
        for d in corpus.values():
            for para in _paragraphs(d.text):
                toks = tokenize(para)
                if not toks:
                    continue
                hits = len(q & set(toks))
                title_hits = len(q & set(tokenize(d.title)))
                if hits:
                    scored.append((hits + 0.5 * title_hits, d, para))
        scored.sort(key=lambda x: (-x[0], x[1].doc_id))
        out, used = [], set()
        for score, d, para in scored:
            if d.doc_id in used:
                continue
            used.add(d.doc_id)
            reg.seen_doc_ids.add(d.doc_id)
            out.append({"doc_id": d.doc_id, "title": d.title, "score": round(score, 2), "snippet": para[:400]})
            if len(out) == k:
                break
        return json.dumps({"results": out})

    def read_doc(doc_id: str) -> str:
        if doc_id not in corpus:
            raise ToolError(f"No document '{doc_id}'. Use search_docs to find valid doc_ids.")
        reg.seen_doc_ids.add(doc_id)
        return corpus[doc_id].text[:4000]

    def calculate(expression: str) -> str:
        return str(safe_eval(expression))

    reg.register(Tool(
        "search_docs",
        "Keyword-search the local research notes. Returns up to k results as JSON "
        "(doc_id, title, snippet). Use short, specific queries; call again with different terms "
        "if results look off-topic. Cite findings by doc_id.",
        {"type": "object", "properties": {"query": {"type": "string"}, "k": {"type": "integer"}},
         "required": ["query"], "additionalProperties": False},
        search_docs,
    ))
    reg.register(Tool(
        "read_doc",
        "Read the full text of one note by doc_id (as returned by search_docs). Use when a snippet "
        "is promising but incomplete.",
        {"type": "object", "properties": {"doc_id": {"type": "string"}},
         "required": ["doc_id"], "additionalProperties": False},
        read_doc,
    ))
    reg.register(Tool(
        "calculate",
        "Evaluate an arithmetic expression, e.g. '15 * 0.8'. Supports + - * / ** % and sqrt/log/min/max.",
        {"type": "object", "properties": {"expression": {"type": "string"}},
         "required": ["expression"], "additionalProperties": False},
        calculate,
    ))
    return reg
