"""Task lists for managers: agents with a team of other agents under them.

An agent with a team gets three tools (create_task, update_task, list_tasks) and the guide in
tasks.md; an agent without one doesn't. Override either way with Agent(task_list=True/False).
Turned on with no team, the agent can only assign tasks to itself, to plan its own steps. The lists are kept in code, in data/tasks.db, so
tasks are never forgotten or invented and survive restarts.

Each list belongs to one conversation and one agent (its owner). When main calls support in the
same conversation, they keep separate lists. Show them all with: plugaroo tasks
"""

from __future__ import annotations

import sqlite3
from collections.abc import Iterable
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

from . import privacy
from .db import connect, data_dir, reseal
from .history import History
from .tools import Tool, ToolError

DB_PATH: Path | None = None  # None: data_dir() / "tasks.db", looked up on each use


def db_path() -> Path:
    return DB_PATH or data_dir() / "tasks.db"
GUIDE = Path(__file__).with_name("tasks.md")  # added to a manager's system prompt

Status = Literal["open", "done", "failed"]


# --- Storage -------------------------------------------------------------------------------------

TEXT_COLUMNS = ["title", "note"]  # may hold customer details: masked and encrypted


def _connect() -> sqlite3.Connection:
    db = connect(db_path())
    db.row_factory = sqlite3.Row
    db.execute(
        "CREATE TABLE IF NOT EXISTS tasks (id INTEGER PRIMARY KEY, conversation_id TEXT, owner TEXT, title TEXT, "
        "assignee TEXT, status TEXT, note TEXT, created_at TEXT, updated_at TEXT)"
    )
    return db


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def save_task(conversation_id: str, owner: str, title: str, assignee: str) -> int:
    with closing(_connect()) as db, db:
        return db.execute(
            "INSERT INTO tasks (conversation_id, owner, title, assignee, status, note, created_at, updated_at) "
            "VALUES (?, ?, ?, ?, 'open', '', ?, ?) RETURNING id",
            (conversation_id, owner, privacy.protect(title), assignee, _now(), _now()),
        ).fetchone()["id"]


def change_task(conversation_id: str, owner: str, task_id: int, status: Status, note: str) -> bool:
    """Returns False if the task isn't in this owner's list for this conversation."""
    with closing(_connect()) as db, db:
        changed = db.execute(
            "UPDATE tasks SET status = ?, note = ?, updated_at = ? WHERE id = ? AND conversation_id = ? AND owner = ?",
            (status, privacy.protect(note), _now(), task_id, conversation_id, owner),
        ).rowcount
    return changed == 1


def find_tasks(conversation_id: str | None = None, owner: str | None = None) -> list[dict]:
    """Tasks filtered by conversation and owner; leave both out for every task."""
    where, values = [], []
    if conversation_id is not None:
        where.append("conversation_id = ?")
        values.append(conversation_id)
    if owner is not None:
        where.append("owner = ?")
        values.append(owner)
    sql = "SELECT * FROM tasks" + (" WHERE " + " AND ".join(where) if where else "") + " ORDER BY id"
    with closing(_connect()) as db:
        rows = db.execute(sql, values).fetchall()
    return [{**dict(r), **{c: privacy.unseal(r[c]) for c in TEXT_COLUMNS}} for r in rows]


def delete_conversation(conversation_id: str) -> int:
    with closing(_connect()) as db, db:
        return db.execute("DELETE FROM tasks WHERE conversation_id = ?", (conversation_id,)).rowcount


def purge(before: datetime) -> int:
    with closing(_connect()) as db, db:
        return db.execute("DELETE FROM tasks WHERE updated_at < ?",
                          (before.astimezone(timezone.utc).isoformat(timespec="seconds"),)).rowcount


def rewrite() -> int:
    with closing(_connect()) as db, db:
        return reseal(db, "tasks", "id", TEXT_COLUMNS)


def reminder(conversation_id: str, owner: str) -> str | None:
    """The note sent back to a manager that tries to reply while its task list has open tasks."""
    open_tasks = [t for t in find_tasks(conversation_id, owner) if t["status"] == "open"]
    if not open_tasks:
        return None
    return ("Automatic check: your reply was not sent, because your task list still has open tasks:\n"
            f"{_format(open_tasks)}\n\nFinish them, or mark each one done or failed with update_task. If one "
            "can't go ahead until the customer answers, mark it failed with a note saying what you need, "
            "and ask for it in your reply. Then write your whole reply again.")


# --- Tools ---------------------------------------------------------------------------------------

class NewTask(BaseModel):
    title: str = Field(description="One step of the work, short and specific")
    assignee: str = Field(description="Who does it: yourself, or one of your specialists, by name")


class TaskUpdate(BaseModel):
    task_id: int
    status: Literal["done", "failed"]
    note: str = Field(description="The outcome in one sentence, e.g. what the specialist found or why it failed")


class NoInput(BaseModel):
    pass


def _format(rows) -> str:
    if not rows:
        return "No tasks yet."
    return "\n".join(
        f"#{t['id']} [{t['status']}] {t['title']} (assigned to {t['assignee']})" + (f": {t['note']}" if t["note"] else "")
        for t in rows
    )


def task_tools(owner: str, team: Iterable[str]) -> list[Tool]:
    """The task tools for agent `owner`, who can assign work to itself or to the names in `team`."""
    team = set(team)
    allowed = {owner} | team

    def create_task(task: NewTask, history: History) -> str:
        if task.assignee not in allowed:
            raise ToolError(f"Unknown assignee {task.assignee!r}. Choose one of: {', '.join(sorted(allowed))}")
        return f"Created task #{save_task(history.id, owner, task.title, task.assignee)}."

    def update_task(update: TaskUpdate, history: History) -> str:
        if not change_task(history.id, owner, update.task_id, update.status, update.note):
            raise ToolError(f"There is no task #{update.task_id} in your list")
        return f"Task #{update.task_id} is {update.status}."

    def list_tasks(_: NoInput, history: History) -> str:
        return _format(find_tasks(history.id, owner))

    return [
        Tool("create_task", f"Add a step to your task list. Assign it to yourself ({owner!r})"
             + (f" or one of your specialists: {', '.join(sorted(team))}." if team else "."),
             NewTask, create_task, takes_history=True),
        Tool("update_task", "Mark a task in your list as done or failed, with a note on the outcome.",
             TaskUpdate, update_task, takes_history=True),
        Tool("list_tasks", "Show your task list with each task's status.", NoInput, list_tasks, takes_history=True),
    ]
