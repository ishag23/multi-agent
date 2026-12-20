"""Append-only JSONL tracer. Debugging a multi-agent run without a trace is guesswork:
non-deterministic agents mean you need to see every call, tool result and failure."""
from __future__ import annotations

import json
import threading
import time
from pathlib import Path
from typing import Any


class Tracer:
    def __init__(self, path: str | Path | None = None, echo: bool = False):
        self.path = Path(path) if path else None
        self.echo = echo
        self.events: list[dict[str, Any]] = []
        self._lock = threading.Lock()
        self._t0 = time.monotonic()
        if self.path:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.write_text("")

    def log(self, agent: str, kind: str, **data: Any) -> None:
        event = {"t": round(time.monotonic() - self._t0, 3), "agent": agent, "kind": kind, **data}
        with self._lock:
            self.events.append(event)
            if self.path:
                with self.path.open("a") as f:
                    f.write(json.dumps(event, default=str) + "\n")
        if self.echo:
            brief = {k: v for k, v in data.items() if k in ("tool", "turn", "error", "stop_reason", "msg")}
            print(f"[{event['t']:7.2f}s] {agent:<14} {kind:<12} {brief}")

    def count(self, kind: str) -> int:
        return sum(1 for e in self.events if e["kind"] == kind)
