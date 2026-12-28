"""Conversation history: `History` is one conversation, `HistoryStore` saves them to SQLite.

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
from contextlib import closing
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

from . import privacy
from .db import connect, give_back_lease, insert_order, take_lease, using_postgres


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


_TOP = "json_extract(meta, '$.called_by') IS NULL"  # the agent the customer talks to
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
    """Taken while a turn runs. Within this process: a thread lock. With Postgres, also a lease in
    the database, so another server waits too."""

    __slots__ = ("lock", "key", "depth", "token", "__weakref__")

    def __init__(self, key: str):
        self.lock, self.key, self.depth, self.token = threading.RLock(), key, 0, None

    def __enter__(self):
        self.lock.acquire()
        self.depth += 1
        if self.depth == 1 and using_postgres():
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
    within this process, and with Postgres across servers too. Forgotten once nobody holds it."""
    with _locks_guard:
        lock = _locks.get((id, agent))
        if lock is None:
            lock = _locks[(id, agent)] = _Lock(f"{id}\x1f{agent}")
        return lock


class SaveConflict(RuntimeError):
    """The saved conversation changed since this copy was loaded (e.g. another server process
    answered a message in the same chat meanwhile, or it was deleted). Nothing was saved."""


class HistoryStore:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        if not using_postgres():
            self.path.parent.mkdir(parents=True, exist_ok=True)
        with closing(self._connect()) as db, db:
            # Older SQLite files are upgraded in place; a Postgres database starts with every column.
            columns = [] if using_postgres() else [row[1] for row in db.execute("PRAGMA table_info(conversations)")]
            if columns and "meta" not in columns:  # saved before specialists had memory
                db.execute("ALTER TABLE conversations RENAME TO conversations_old")
            db.execute(
                "CREATE TABLE IF NOT EXISTS conversations (id TEXT, agent TEXT, system TEXT, messages TEXT, "
                "meta TEXT, updated_at TEXT, archive TEXT DEFAULT '[]', "
                + ("seq BIGSERIAL, " if using_postgres() else "")  # the order rows were added (SQLite: rowid)
                + "PRIMARY KEY (id, agent))"
            )
            if columns and "meta" not in columns:
                db.execute("INSERT INTO conversations (id, agent, system, messages, meta, updated_at) "
                           "SELECT id, agent, system, messages, '{}', updated_at FROM conversations_old")
                db.execute("DROP TABLE conversations_old")
            elif columns and "archive" not in columns:  # saved before compaction existed
                db.execute("ALTER TABLE conversations ADD COLUMN archive TEXT DEFAULT '[]'")

    def _connect(self):
        # One connection per call, so a store can be shared between threads.
        return connect(self.path)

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
        with closing(self._connect()) as db, db:
            if expected is None:
                saved = db.execute(
                    "INSERT INTO conversations (id, agent, system, messages, meta, updated_at, archive) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?) ON CONFLICT (id, agent) DO NOTHING",
                    (history.id, history.agent, history.system, messages, json.dumps(meta), now, archive)).rowcount
            else:
                saved = db.execute(
                    "UPDATE conversations SET system = ?, messages = ?, meta = ?, updated_at = ?, archive = ? "
                    "WHERE id = ? AND agent = ? AND COALESCE(CAST(json_extract(meta, '$.revision') AS INTEGER), 0) = ?",
                    (history.system, messages, json.dumps(meta), now, archive, history.id, history.agent,
                     expected)).rowcount
        if not saved:
            raise SaveConflict(f"Conversation {history.id} ({history.agent}) changed or was deleted since it was "
                               "loaded; nothing was saved. Load it again and retry.")
        history.meta["revision"] = meta["revision"]

    def load(self, id: str, agent: str | None = None) -> History:
        """One agent's record of a conversation; leave out agent for the one the customer talked to."""
        where, values = ("agent = ?", (id, agent)) if agent else (_TOP, (id,))
        with closing(self._connect()) as db:
            row = db.execute(f"SELECT agent, system, messages, meta, archive FROM conversations WHERE id = ? AND {where}",
                             values).fetchone()
        if row is None:
            raise LookupError(f"No saved conversation {id}" + (f" for agent {agent}" if agent else ""))
        name, system, messages, meta, archive = row
        messages, meta = json.loads(privacy.unseal(messages)), json.loads(meta or "{}")
        meta.setdefault("revision", 0)  # records saved before revisions existed
        if meta.get("masked"):
            # The saved copy differs from what Claude saw (card numbers masked), so its reasoning
            # blocks no longer match and are left out. Every later request then starts the same way.
            messages = _without_thinking(messages)
        return History(name, system, messages, id, meta, json.loads(privacy.unseal(archive) or "[]"))

    def revision(self, id: str, agent: str) -> int | None:
        """How many times this record was saved; None if it never was."""
        with closing(self._connect()) as db:
            row = db.execute("SELECT CAST(json_extract(meta, '$.revision') AS INTEGER) FROM conversations WHERE id = ? AND agent = ?",
                             (id, agent)).fetchone()
        return None if row is None else row[0] or 0

    def agents(self, id: str) -> list[str]:
        """Every agent with a record of this conversation: the customer's, then its specialists'."""
        with closing(self._connect()) as db:
            return [row[0] for row in db.execute(
                f"SELECT agent FROM conversations WHERE id = ? ORDER BY NOT ({_TOP}), {insert_order()}", (id,))]

    def recent(self, agent: str, limit: int = 20) -> list[tuple[str, str]]:
        """(id, last updated in UTC) of the agent's latest conversations, newest first."""
        with closing(self._connect()) as db:
            return db.execute(
                f"SELECT id, updated_at FROM conversations WHERE agent = ? AND {_TOP} "
                f"ORDER BY updated_at DESC, {insert_order()} DESC LIMIT ?",
                (agent, limit),
            ).fetchall()

    # --- For plugaroo data ---------------------------------------------------------------------

    def delete_conversation(self, id: str) -> int:
        with closing(self._connect()) as db, db:
            return db.execute("DELETE FROM conversations WHERE id = ?", (id,)).rowcount

    def purge(self, before: datetime) -> int:
        """Delete conversations (every agent's record) last changed before `before`."""
        with closing(self._connect()) as db, db:
            return db.execute(
                "DELETE FROM conversations WHERE id IN "
                "(SELECT id FROM conversations GROUP BY id HAVING MAX(updated_at) < ?)",
                (before.astimezone(timezone.utc).isoformat(timespec="seconds"),),
            ).rowcount

    def rewrite(self) -> int:
        """Mask card numbers in, and encrypt with the current key, every saved conversation."""
        with closing(self._connect()) as db, db:
            rows = db.execute("SELECT id, agent, messages, meta, archive FROM conversations").fetchall()
            for id, agent, messages, meta, archive in rows:
                messages, archive = json.loads(privacy.unseal(messages)), json.loads(privacy.unseal(archive) or "[]")
                masked_messages, masked_archive = privacy.mask(messages), privacy.mask(archive)
                meta = json.loads(meta or "{}")
                if masked_messages != messages or masked_archive != archive:
                    meta["masked"] = True
                db.execute("UPDATE conversations SET messages = ?, archive = ?, meta = ? WHERE id = ? AND agent = ?",
                           (privacy.seal(json.dumps(masked_messages, ensure_ascii=False)),
                            privacy.seal(json.dumps(masked_archive, ensure_ascii=False)), json.dumps(meta), id, agent))
        return len(rows)

    def delete(self, id: str, agent: str | None = None) -> None:
        """Delete one agent's record, or with no agent, the whole conversation and every specialist's memory of it."""
        with closing(self._connect()) as db, db:
            if agent:
                db.execute("DELETE FROM conversations WHERE id = ? AND agent = ?", (id, agent))
            else:
                db.execute("DELETE FROM conversations WHERE id = ?", (id,))
