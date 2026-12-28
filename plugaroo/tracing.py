"""Tracing: a record of everything that happens for one message, kept in data/traces.db.

Every step is a span: an agent's turn, each model call (with its tokens) and each tool call (with
its input and output). Steps inside a step become its children, so when main asks support, which
asks triage, the whole chain is one tree: a trace. Show traces with: plugaroo trace

Turn it off with AGENT_TRACING=off. To also send traces to Langfuse or another OpenTelemetry
backend, see otel.py. Traces hold customer messages and replies, saved like the chat
history: card numbers masked, encrypted with AGENT_DATA_KEY. A failure to save a trace is logged
and never breaks the chat.
"""

from __future__ import annotations

import logging
import os
import time
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from secrets import token_hex

from . import otel, privacy
from .db import data_dir
from .storage import Schema, reseal, table

log = logging.getLogger(__name__)

DB_PATH: Path | None = None  # None: data_dir() / "traces.db", looked up on each use


def db_path() -> Path:
    return DB_PATH or data_dir() / "traces.db"
MAX_TEXT = 20_000  # characters kept per input or output


def enabled() -> bool:
    return os.getenv("AGENT_TRACING", "on").strip().lower() not in ("off", "0", "false", "no")


_CLOCK_OFFSET = time.time() - time.perf_counter()


def now() -> float:
    """The time as a Unix timestamp, to the microsecond. time.time() alone only ticks every ~15 ms
    on Windows before Python 3.13, so a span and its first child could get the same start time and
    show in the wrong order."""
    return _CLOCK_OFFSET + time.perf_counter()


@dataclass
class Span:
    kind: str  # "agent", "model", "tool" or "hook"
    name: str  # agent name, model id or tool name
    agent: str  # the agent this step belongs to
    conversation_id: str
    input: str = ""
    output: str = ""
    error: str = ""
    input_tokens: int = 0  # not cached
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0
    output_tokens: int = 0
    id: str = field(default_factory=lambda: token_hex(6))
    trace_id: str = ""
    parent_id: str | None = None
    started_at: float = field(default_factory=lambda: now())
    duration_ms: int = 0
    provider: str = ""  # model calls: e.g. "bedrock", "claude", "openai", "gemini", "deepseek" (sent to OpenTelemetry, not saved here)


_current: ContextVar[Span | None] = ContextVar("current_span", default=None)


@contextmanager
def span(kind: str, name: str, *, agent: str, conversation_id: str, input: str = "") -> Iterator[Span]:
    """Record one step. Spans opened inside it become its children."""
    parent = _current.get()
    s = Span(kind, name, agent, conversation_id, input=input)
    s.trace_id = parent.trace_id if parent else s.id
    s.parent_id = parent.id if parent else None
    token = _current.set(s)
    start = time.perf_counter()
    with otel.exported(s):  # does nothing unless OpenTelemetry export is set up
        try:
            yield s
        except BaseException as e:
            s.error = s.error or f"{type(e).__name__}: {e}"
            raise
        finally:
            _current.reset(token)
            s.duration_ms = round((time.perf_counter() - start) * 1000)
            _save(s)


# --- Storage -------------------------------------------------------------------------------------

TEXT_COLUMNS = ["input", "output", "error"]  # customer text: masked and encrypted


SPANS = Schema(
    "spans", key=("id",), indexes=("trace_id", "conversation_id"),
    fields={"id": str, "trace_id": str, "parent_id": str, "kind": str, "name": str, "agent": str,
            "conversation_id": str, "input": str, "output": str, "error": str, "input_tokens": int,
            "cache_read_tokens": int, "cache_write_tokens": int, "output_tokens": int, "started_at": float,
            "duration_ms": int})


def _table():
    return table(SPANS, db_path())


def _save(s: Span) -> None:
    if not enabled():
        return
    try:
        _table().add({"id": s.id, "trace_id": s.trace_id, "parent_id": s.parent_id, "kind": s.kind, "name": s.name,
                      "agent": s.agent, "conversation_id": s.conversation_id, "input": _protect(s.input),
                      "output": _protect(s.output), "error": _protect(s.error), "input_tokens": s.input_tokens,
                      "cache_read_tokens": s.cache_read_tokens, "cache_write_tokens": s.cache_write_tokens,
                      "output_tokens": s.output_tokens, "started_at": s.started_at, "duration_ms": s.duration_ms})
    except Exception:
        log.exception("Could not save trace span")


def _protect(text: str) -> str:
    return privacy.seal(privacy.mask_cards(text)[:MAX_TEXT])  # shortened before encrypting


def _open(row) -> dict:
    span = dict(row)
    for column in TEXT_COLUMNS:
        span[column] = privacy.unseal(span[column])
    return span


def load_trace(trace_id: str) -> list[dict]:
    return [_open(r) for r in _table().find({"trace_id": trace_id}, order=("started_at",))]


def delete_conversation(conversation_id: str) -> int:
    return _table().remove({"conversation_id": conversation_id})


def purge(before: datetime) -> int:
    return _table().remove_before("started_at", before.timestamp())


def rewrite() -> int:
    return reseal(_table(), TEXT_COLUMNS)


def recent_traces(limit: int = 20, conversation_id: str | None = None) -> list[dict]:
    """The first step of each trace, newest first, with the trace's totals."""
    where = {"parent_id": None, **({"conversation_id": conversation_id} if conversation_id else {})}
    found = []
    for root in _table().find(where, order=("started_at",), newest_first=True, limit=limit):
        spans = _table().find({"trace_id": root["trace_id"]}, fields=("kind", "input_tokens", "cache_read_tokens",
                                                                      "cache_write_tokens", "output_tokens"))
        found.append({**_open(root), "model_calls": sum(s["kind"] == "model" for s in spans),
                      **{name: sum(s[f] or 0 for s in spans) for name, f in (
                          ("in_tokens", "input_tokens"), ("read_tokens", "cache_read_tokens"),
                          ("write_tokens", "cache_write_tokens"), ("out_tokens", "output_tokens"))}})
    return found


# --- Totals --------------------------------------------------------------------------------------

@dataclass
class Totals:
    model_calls: int = 0
    input_tokens: int = 0
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0
    output_tokens: int = 0

    @classmethod
    def of(cls, spans) -> Totals:
        t = cls()
        for s in spans:
            if s["kind"] == "model":
                t.model_calls += 1
                t.input_tokens += s["input_tokens"]
                t.cache_read_tokens += s["cache_read_tokens"]
                t.cache_write_tokens += s["cache_write_tokens"]
                t.output_tokens += s["output_tokens"]
        return t

    @property
    def all_input_tokens(self) -> int:
        return self.input_tokens + self.cache_read_tokens + self.cache_write_tokens

    def cost(self) -> float | None:
        """Estimated USD from AGENT_PRICE_INPUT and AGENT_PRICE_OUTPUT (per million tokens), if set.
        Cache reads are priced at 0.1x input and cache writes at 1.25x."""
        try:
            price_in = float(os.environ["AGENT_PRICE_INPUT"])
            price_out = float(os.environ["AGENT_PRICE_OUTPUT"])
        except (KeyError, ValueError):
            return None
        tokens_in = self.input_tokens + 0.1 * self.cache_read_tokens + 1.25 * self.cache_write_tokens
        return (tokens_in * price_in + self.output_tokens * price_out) / 1_000_000

    def describe(self) -> str:
        cost = self.cost()
        return (f"{self.model_calls} model calls, in={self.all_input_tokens:,} (cached {self.cache_read_tokens:,}) "
                f"out={self.output_tokens:,}" + (f", ~${cost:.4f}" if cost is not None else ""))
