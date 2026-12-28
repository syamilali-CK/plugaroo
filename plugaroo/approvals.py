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
from datetime import datetime, timezone
from importlib import import_module
from pathlib import Path

from . import db, privacy, tracing
from .db import data_dir
from .history import History, HistoryStore
from .storage import Schema, reseal, table
from .tools import Tool

DB_PATH: Path | None = None  # None: data_dir() / "approvals.db", looked up on each use


def db_path() -> Path:
    return DB_PATH or data_dir() / "approvals.db"
TEXT_COLUMNS = ["input", "note", "result"]
MASKED_COLUMNS = ["note", "result"]  # input is only encrypted: see above
DECIDED = ("done", "failed", "rejected")  # final states; "pending" and "running" come before


APPROVALS = Schema(
    "approvals", key=("number",), numbered=True, indexes=("conversation_id", "status"),
    fields={"number": int, "conversation_id": str, "agent": str, "tool": str, "module": str, "input": str,
            "status": str, "decided_by": str, "note": str, "result": str, "created_at": str, "decided_at": str})


def _table():
    return table(APPROVALS, db_path())


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _open(row) -> dict:
    return {**row, **{c: privacy.unseal(row[c]) for c in TEXT_COLUMNS}}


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
    # The same request again while it waits: no second entry.
    for row in _table().find({"conversation_id": conversation_id, "agent": agent, "tool": tool.name,
                              "status": "pending"}):
        if privacy.unseal(row["input"]) == data:
            return waiting(row["number"])
    number = _table().add_numbered({"conversation_id": conversation_id, "agent": agent, "tool": tool.name,
                                    "module": tool.function.__module__, "input": privacy.seal(data),
                                    "status": "pending", "created_at": _now()})
    return waiting(number)


def waiting(number: int) -> str:
    return (f"Not done yet: this needs approval from a person on the team (request #{number}). Tell the "
            "customer it's been sent for approval and they'll hear the outcome; don't say it's done.")


def list_approvals(status: str | None = None, conversation_id: str | None = None) -> list[dict]:
    where = {k: v for k, v in (("status", status), ("conversation_id", conversation_id)) if v}
    return [_open(r) for r in _table().find(where, order=("number",))]

def decide(number: int, approve: bool, *, note: str = "", by: str | None = None,
           store: HistoryStore | None = None) -> dict:
    """Approve (and run the tool now) or reject a waiting request. `store` gives tools that need
    the conversation its saved copy. Returns the updated request."""
    by = by or getpass.getuser()
    # Only one person can decide: the second finds it no longer pending.
    if not _table().change({"number": number}, {"status": "running" if approve else "rejected", "decided_by": by,
                                                "note": privacy.protect(note), "decided_at": _now()},
                           only_if={"status": "pending"}):
        found = _table().get({"number": number})
        raise LookupError(f"No request #{number}" if found is None else
                          f"Request #{number} was already decided: {found['status']}")
    if approve:
        status, result = _run(_open(_table().get({"number": number})), store)
        _table().change({"number": number}, {"status": status, "result": privacy.protect(result)})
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
    if not db.shared() and not db_path().exists():  # nothing was ever sent for approval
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
    return _table().remove({"conversation_id": conversation_id})


def purge(before: datetime) -> int:
    """Delete decided requests older than `before`. Waiting ones are kept."""
    return _table().remove_before("created_at", before.astimezone(timezone.utc).isoformat(timespec="seconds"),
                                  keep={"status": "pending"})


def rewrite() -> int:
    count = reseal(_table(), MASKED_COLUMNS)
    for row in _table().rows():  # input is only re-encrypted
        _table().change({"number": row["number"]}, {"input": privacy.seal(privacy.unseal(row["input"]))})
    return count
