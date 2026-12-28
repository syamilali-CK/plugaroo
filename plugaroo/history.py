"""Conversation history: `History` is one conversation, `HistoryStore` saves them (see storage/).

A conversation is saved once per agent that took part: the agent the customer talks to, plus the
memory of each specialist it called (meta["called_by"] says who called it). All share one id.

Saved copies have card numbers masked and, with AGENT_DATA_KEY set, are encrypted: see privacy.py.
"""

from __future__ import annotations

import json
import secrets
import threading
import weakref
from collections.abc import Iterator
import sqlite3
from contextlib import closing
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

from . import privacy
from . import db
from .storage import ADDED, Schema, give_back_lease, table, take_lease


@dataclass
class History:
    """One conversation, in the exact form it is sent to Claude. Only ever add to the end:
    changing earlier messages breaks the prompt cache and Claude's thinking blocks."""

    agent: str
    system: str  # fixed for the whole conversation, for the same reason
    messages: list[dict] = field(default_factory=list)
    id: str = field(default_factory=lambda: secrets.token_hex(6))
    meta: dict = field(default_factory=dict)  # bookkeeping, e.g. {"called_by": "main", "seen": 4}
    # Messages replaced by a summary (see plugaroo/compaction.py): kept, never sent to Claude.
    archive: list[dict] = field(default_factory=list)

    def add(self, role: str, content: str | list[dict]) -> None:
        self.messages.append({"role": role, "content": content})

    def undo_to(self, length: int) -> None:
        """Forget everything after the first `length` messages."""
        del self.messages[length:]

    @property
    def compacted(self) -> bool:
        """True once older messages were replaced by a summary, which is then messages[0]."""
        return bool(self.meta.get("compactions"))

    def transcript(self) -> Iterator[tuple[str, str]]:
        """(role, text) of what the agent works from: no thinking, no tool traffic. After a
        compaction it starts with ("summary", text)."""
        for i, (role, text) in enumerate(_texts(self.messages)):
            yield ("summary" if i == 0 and self.compacted else role), text

    def full_transcript(self) -> Iterator[tuple[str, str]]:
        """(role, text) of the whole conversation as the customer saw it, summaries left out."""
        yield from _texts(self.archive)
        yield from _texts(self.messages[1:] if self.compacted else self.messages)


def is_note(message: dict) -> bool:
    """A note from the framework to the agent, e.g. a reminder about open tasks. Customers'
    messages are saved as plain strings, or with files as text plus file blocks, so a customer
    can't write one."""
    content = message["content"]
    return (message["role"] == "user" and isinstance(content, list) and any(b["type"] == "text" for b in content)
            and not any(b["type"] == "file" for b in content))


def files_in(messages: list[dict]) -> list[dict]:
    """The file references in customers' messages, in order (see plugaroo/files.py)."""
    return [b for m in messages if m["role"] == "user" and isinstance(m["content"], list)
            for b in m["content"] if b["type"] == "file"]


def _texts(messages: list[dict]) -> Iterator[tuple[str, str]]:
    for i, message in enumerate(messages):
        if is_note(message):
            continue
        if message["role"] == "assistant" and i + 1 < len(messages) and is_note(messages[i + 1]):
            continue  # a draft the framework sent back with a note: the customer never saw it
        content = message["content"]
        if not isinstance(content, str):
            sent = [f"[sent {block['name']}]" for block in content if block["type"] == "file"]
            content = " ".join(["".join(block["text"] for block in content if block["type"] == "text"), *sent]).strip()
        if content:
            yield message["role"], content


THINKING = ("thinking", "redacted_thinking")  # Claude's reasoning: valid only after the exact messages it saw


def _without_thinking(messages: list[dict]) -> list[dict]:
    out = []
    for message in messages:
        content = message["content"]
        if message["role"] == "assistant" and isinstance(content, list):
            kept = [b for b in content if b["type"] not in THINKING]
            if kept and len(kept) < len(content):
                message = {**message, "content": kept}
        out.append(message)
    return out


# --- One turn at a time per conversation ---------------------------------------------------------

class _Lock:
    """Taken while a turn runs. Within this process: a thread lock. With a shared database
    (Postgres, DynamoDB), also a lease in it, so another server waits too."""

    __slots__ = ("lock", "key", "depth", "token", "__weakref__")

    def __init__(self, key: str):
        self.lock, self.key, self.depth, self.token = threading.RLock(), key, 0, None

    def __enter__(self):
        self.lock.acquire()
        self.depth += 1
        if self.depth == 1 and db.shared():
            try:
                self.token = take_lease(self.key)
            except BaseException:
                self.depth -= 1
                self.lock.release()
                raise

    def __exit__(self, *_):
        try:
            self.depth -= 1
            if self.depth == 0 and self.token:
                token, self.token = self.token, None
                give_back_lease(self.key, token)
        finally:
            self.lock.release()


_locks: weakref.WeakValueDictionary[tuple[str, str], _Lock] = weakref.WeakValueDictionary()
_locks_guard = threading.Lock()


def conversation_lock(id: str, agent: str) -> _Lock:
    """Held while an agent works on a conversation, so two messages in the same chat take turns:
    within this process, and with a shared database across servers too. Forgotten once nobody holds it."""
    with _locks_guard:
        lock = _locks.get((id, agent))
        if lock is None:
            lock = _locks[(id, agent)] = _Lock(f"{id}\x1f{agent}")
        return lock


class SaveConflict(RuntimeError):
    """The saved conversation changed since this copy was loaded (e.g. another server process
    answered a message in the same chat meanwhile, or it was deleted). Nothing was saved."""


CONVERSATIONS = Schema(
    "conversations", key=("id", "agent"), indexes=("agent",),
    fields={"id": str, "agent": str, "system": str, "messages": str, "meta": str, "updated_at": str,
            "archive": str, "revision": int})


def _top(record: dict) -> bool:
    """The record of the agent the customer talks to (not a specialist's memory)."""
    return json.loads(record.get("meta") or "{}").get("called_by") is None


def _upgrade_sqlite(path: Path) -> None:
    """A SQLite file saved before specialists had memory had one record per conversation."""
    if db.shared() or not path.exists():
        return
    with closing(sqlite3.connect(path)) as conn, conn:
        columns = [row[1] for row in conn.execute("PRAGMA table_info(conversations)")]
        if columns and "meta" not in columns:
            conn.execute("ALTER TABLE conversations RENAME TO conversations_old")
            conn.execute("CREATE TABLE conversations (id TEXT, agent TEXT, system TEXT, messages TEXT, meta TEXT, "
                         "updated_at TEXT, PRIMARY KEY (id, agent))")
            conn.execute("INSERT INTO conversations (id, agent, system, messages, meta, updated_at) "
                         "SELECT id, agent, system, messages, '{}', updated_at FROM conversations_old")
            conn.execute("DROP TABLE conversations_old")


class HistoryStore:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        _upgrade_sqlite(self.path)
        self.table = table(CONVERSATIONS, self.path)
        if "revision" in getattr(self.table, "added", ()):  # saved before revisions had their own field
            for r in self.table.find(fields=("id", "agent", "meta")):
                self.table.change({"id": r["id"], "agent": r["agent"]},
                                  {"revision": json.loads(r["meta"] or "{}").get("revision", 0)})

    def save(self, history: History) -> None:
        """Save only if the saved copy is still the one this history was loaded from (or last saved
        as): its revision. Otherwise raise SaveConflict instead of overwriting another process's
        work. A history never saved before is only added if no record exists yet."""
        messages, archive = privacy.mask(history.messages), privacy.mask(history.archive)
        if messages != history.messages or archive != history.archive:
            history.meta["masked"] = True  # see load()
        expected = history.meta.get("revision")  # see also Agent._catch_up
        meta = {**history.meta, "revision": (expected or 0) + 1}
        messages = privacy.seal(json.dumps(messages, ensure_ascii=False))
        archive = privacy.seal(json.dumps(archive, ensure_ascii=False))
        now = datetime.now(timezone.utc).isoformat(timespec="seconds")
        record = {"system": history.system, "messages": messages, "meta": json.dumps(meta), "updated_at": now,
                  "archive": archive, "revision": meta["revision"]}
        key = {"id": history.id, "agent": history.agent}
        if expected is None:
            saved = self.table.add({**key, **record})
        else:
            saved = self.table.change(key, record, only_if={"revision": expected})
        if not saved:
            raise SaveConflict(f"Conversation {history.id} ({history.agent}) changed or was deleted since it was "
                               "loaded; nothing was saved. Load it again and retry.")
        history.meta["revision"] = meta["revision"]

    def load(self, id: str, agent: str | None = None) -> History:
        """One agent's record of a conversation; leave out agent for the one the customer talked to."""
        if agent:
            row = self.table.get({"id": id, "agent": agent})
        else:
            row = next(iter(self.table.find({"id": id}, keep=_top, limit=1)), None)
        if row is None:
            raise LookupError(f"No saved conversation {id}" + (f" for agent {agent}" if agent else ""))
        name, system, messages, meta, archive = (row[f] for f in ("agent", "system", "messages", "meta", "archive"))
        messages, meta = json.loads(privacy.unseal(messages)), json.loads(meta or "{}")
        meta.setdefault("revision", 0)  # records saved before revisions existed
        if meta.get("masked"):
            # The saved copy differs from what Claude saw (card numbers masked), so its reasoning
            # blocks no longer match and are left out. Every later request then starts the same way.
            messages = _without_thinking(messages)
        return History(name, system, messages, id, meta, json.loads(privacy.unseal(archive) or "[]"))

    def revision(self, id: str, agent: str) -> int | None:
        """How many times this record was saved; None if it never was."""
        row = self.table.get({"id": id, "agent": agent})
        return None if row is None else row["revision"] or 0

    def agents(self, id: str) -> list[str]:
        """Every agent with a record of this conversation: the customer's, then its specialists'."""
        rows = self.table.find({"id": id}, order=(ADDED,), fields=("agent", "meta"))
        return [r["agent"] for r in sorted(rows, key=lambda r: not _top(r))]

    def recent(self, agent: str, limit: int = 20) -> list[tuple[str, str]]:
        """(id, last updated in UTC) of the agent's latest conversations, newest first."""
        rows = self.table.find({"agent": agent}, order=("updated_at", ADDED), newest_first=True, limit=limit,
                               fields=("id", "updated_at", "meta"), keep=_top)
        return [(r["id"], r["updated_at"]) for r in rows]

    # --- For plugaroo data ---------------------------------------------------------------------

    def delete_conversation(self, id: str) -> int:
        return self.table.remove({"id": id})

    def purge(self, before: datetime) -> int:
        """Delete conversations (every agent's record) last changed before `before`."""
        cutoff, latest = before.astimezone(timezone.utc).isoformat(timespec="seconds"), {}
        for r in self.table.find(fields=("id", "updated_at")):
            latest[r["id"]] = max(latest.get(r["id"], ""), r["updated_at"] or "")
        return sum(self.table.remove({"id": id}) for id, at in latest.items() if at < cutoff)

    def rewrite(self) -> int:
        """Mask card numbers in, and encrypt with the current key, every saved conversation."""
        count = 0
        for row in self.table.rows():
            messages = json.loads(privacy.unseal(row["messages"]))
            archive = json.loads(privacy.unseal(row["archive"]) or "[]")
            masked_messages, masked_archive = privacy.mask(messages), privacy.mask(archive)
            meta = json.loads(row["meta"] or "{}")
            if masked_messages != messages or masked_archive != archive:
                meta["masked"] = True
            self.table.change({"id": row["id"], "agent": row["agent"]},
                              {"messages": privacy.seal(json.dumps(masked_messages, ensure_ascii=False)),
                               "archive": privacy.seal(json.dumps(masked_archive, ensure_ascii=False)),
                               "meta": json.dumps(meta)})
            count += 1
        return count

    def delete(self, id: str, agent: str | None = None) -> None:
        """Delete one agent's record, or with no agent, the whole conversation and every specialist's memory of it."""
        self.table.remove({"id": id, "agent": agent} if agent else {"id": id})
