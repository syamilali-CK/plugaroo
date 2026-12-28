"""Approval by a person before a tool runs, kept in data/approvals.db.

An agent lists the tools that need approval in its agent.py: approval=["issue_refund"]. When the
model calls one, the tool does not run: the request goes into this queue, and the model is told to
let the customer know it's waiting. Staff decide later with plugaroo approvals:

    plugaroo approvals list
    plugaroo approvals approve 7
    plugaroo approvals reject 7 --note "Order already refunded"

Approving runs the tool then, with the input the model gave. Each agent of the conversation is told
the outcome at the start of its next turn, so the bot knows it next time the customer writes.

Notes and results are saved masked and encrypted, like the chat history. The tool input is
encrypted but not masked, because the tool needs it exactly as given when it runs.
delete_conversation, purge and rewrite are used by plugaroo data.
"""

from __future__ import annotations

import getpass
import json
import sqlite3
from contextlib import closing
from datetime import datetime, timezone
from importlib import import_module
from pathlib import Path

from . import privacy, tracing
from .db import connect, data_dir, reseal
from .history import History, HistoryStore
from .tools import Tool

DB_PATH: Path | None = None  # None: data_dir() / "approvals.db", looked up on each use


def db_path() -> Path:
    return DB_PATH or data_dir() / "approvals.db"
TEXT_COLUMNS = ["input", "note", "result"]
MASKED_COLUMNS = ["note", "result"]  # input is only encrypted: see above
DECIDED = ("done", "failed", "rejected")  # final states; "pending" and "running" come before


def _connect() -> sqlite3.Connection:
    db = connect(db_path())
    db.row_factory = sqlite3.Row
    db.execute(
        "CREATE TABLE IF NOT EXISTS approvals (number INTEGER PRIMARY KEY, conversation_id TEXT, agent TEXT, "
        "tool TEXT, module TEXT, input TEXT, status TEXT, decided_by TEXT, note TEXT, result TEXT, "
        "created_at TEXT, decided_at TEXT)"
    )
    db.execute("CREATE INDEX IF NOT EXISTS approvals_conversation ON approvals (conversation_id)")
    return db


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _open(row: sqlite3.Row) -> dict:
    return {**dict(row), **{c: privacy.unseal(row[c]) for c in TEXT_COLUMNS}}


def check(tool: Tool) -> None:
    """The tool must be importable on its own (made with @tool at the top of a module), because it
    runs later, in whatever process the approval is given from."""
    module = tool.function.__module__
    try:
        found = getattr(import_module(module), tool.name, None)
    except ImportError:
        found = None
    if not isinstance(found, Tool) or found.function is not tool.function:
        raise ValueError(f"Tool {tool.name} needs approval, so it must be made with @tool at the top level "
                         f"of a module (like agents/support/tools.py); it was not found as {module}.{tool.name}")


def request(conversation_id: str, agent: str, tool: Tool, raw_input: object) -> str:
    """Queue a call for approval. Returns what the model is told."""
    try:
        args = tool.input_model.model_validate(raw_input)
    except Exception as e:
        return f"Invalid input: {e}"
    data = args.model_dump_json()
    with closing(_connect()) as db, db:
        # The same request again while it waits: no second entry.
        for row in db.execute("SELECT number, input FROM approvals WHERE conversation_id = ? AND agent = ? "
                              "AND tool = ? AND status = 'pending'", (conversation_id, agent, tool.name)):
            if privacy.unseal(row["input"]) == data:
                return waiting(row["number"])
        number = db.execute(
            "INSERT INTO approvals (conversation_id, agent, tool, module, input, status, created_at) "
            "VALUES (?, ?, ?, ?, ?, 'pending', ?) RETURNING number",
            (conversation_id, agent, tool.name, tool.function.__module__, privacy.seal(data), _now()),
        ).fetchone()["number"]
    return waiting(number)


def waiting(number: int) -> str:
    return (f"Not done yet: this needs approval from a person on the team (request #{number}). Tell the "
            "customer it's been sent for approval and they'll hear the outcome; don't say it's done.")


def list_approvals(status: str | None = None, conversation_id: str | None = None) -> list[dict]:
    where, values = [], []
    if status:
        where.append("status = ?")
        values.append(status)
    if conversation_id:
        where.append("conversation_id = ?")
        values.append(conversation_id)
    sql = "SELECT * FROM approvals" + (f" WHERE {' AND '.join(where)}" if where else "") + " ORDER BY number"
    with closing(_connect()) as db:
        return [_open(r) for r in db.execute(sql, values)]


def decide(number: int, approve: bool, *, note: str = "", by: str | None = None,
           store: HistoryStore | None = None) -> dict:
    """Approve (and run the tool now) or reject a waiting request. `store` gives tools that need
    the conversation its saved copy. Returns the updated request."""
    by = by or getpass.getuser()
    with closing(_connect()) as db, db:
        # Only one person can decide: the second finds it no longer pending.
        row = db.execute("UPDATE approvals SET status = ?, decided_by = ?, note = ?, decided_at = ? "
                         "WHERE number = ? AND status = 'pending' RETURNING *",
                         ("running" if approve else "rejected", by, privacy.protect(note), _now(), number)).fetchone()
        if row is None:
            found = db.execute("SELECT status FROM approvals WHERE number = ?", (number,)).fetchone()
            raise LookupError(f"No request #{number}" if found is None else
                              f"Request #{number} was already decided: {found['status']}")
    if approve:
        status, result = _run(_open(row), store)
        with closing(_connect()) as db, db:
            db.execute("UPDATE approvals SET status = ?, result = ? WHERE number = ?",
                       (status, privacy.protect(result), number))
    return next(r for r in list_approvals() if r["number"] == number)


def _run(entry: dict, store: HistoryStore | None) -> tuple[str, str]:
    """Run the approved tool. Returns (status, result text)."""
    try:
        tool = getattr(import_module(entry["module"]), entry["tool"])
    except (ImportError, AttributeError):
        return "failed", f"The tool {entry['tool']} could not be found in {entry['module']}."
    history = None
    if store and tool.takes_history:
        try:
            history = store.load(entry["conversation_id"], entry["agent"])
        except LookupError:
            pass
    history = history or History(entry["agent"], "", id=entry["conversation_id"])
    with tracing.span("tool", tool.name, agent=entry["agent"], conversation_id=entry["conversation_id"],
                      input=entry["input"]) as step:
        text, is_error = tool.run(json.loads(entry["input"]), history)
        step.output = text
        if is_error:
            step.error = text
    return ("failed" if is_error else "done"), text


def news(conversation_id: str, told: list[int]) -> tuple[str | None, list[int]]:
    """A note on requests in this conversation decided since `told`, for the agent's next turn.
    Returns (note or None, the numbers it covers)."""
    if not db_path().exists():  # nothing was ever sent for approval
        return None, []
    rows = [r for r in list_approvals(conversation_id=conversation_id)
            if r["status"] in DECIDED and r["number"] not in told]
    if not rows:
        return None, []
    lines = []
    for r in rows:
        outcome = {"done": "approved and done", "failed": "approved, but it failed when run",
                   "rejected": "rejected, so it was not done"}[r["status"]]
        line = f"- Request #{r['number']} ({r['tool']}): {outcome}."
        if r["result"]:
            line += f" Result: {r['result']}"
        if r["note"]:
            line += f" Note from the team: {r['note']}"
        lines.append(line)
    note = ("Automatic update on requests that needed approval (from the system, not the customer). "
            "Tell the customer about these if it's relevant to them:\n" + "\n".join(lines))
    return note, [r["number"] for r in rows]


# --- For plugaroo data --------------------------------------------------------------------------

def delete_conversation(conversation_id: str) -> int:
    with closing(_connect()) as db, db:
        return db.execute("DELETE FROM approvals WHERE conversation_id = ?", (conversation_id,)).rowcount


def purge(before: datetime) -> int:
    """Delete decided requests older than `before`. Waiting ones are kept."""
    with closing(_connect()) as db, db:
        return db.execute("DELETE FROM approvals WHERE status != 'pending' AND created_at < ?",
                          (before.astimezone(timezone.utc).isoformat(timespec="seconds"),)).rowcount


def rewrite() -> int:
    with closing(_connect()) as db, db:
        count = reseal(db, "approvals", "number", MASKED_COLUMNS)
        for number, data in db.execute("SELECT number, input FROM approvals").fetchall():
            db.execute("UPDATE approvals SET input = ? WHERE number = ?", (privacy.seal(privacy.unseal(data)), number))
        return count
