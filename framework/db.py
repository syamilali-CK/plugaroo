"""Opening the SQLite files in data/ (or AGENT_DATA_DIR), set up for many conversations at once on one server.

Every store opens a new connection per call, so any thread can use it. WAL mode lets readers
carry on while someone writes, and a writer waits its turn (up to BUSY_TIMEOUT) instead of failing.
"""

from __future__ import annotations

import os
import sqlite3
from pathlib import Path

from dotenv import load_dotenv

from . import privacy

load_dotenv()
BUSY_TIMEOUT = 15  # seconds


def data_dir() -> Path:
    """Where the SQLite files live: AGENT_DATA_DIR, or data/ in the project. Read when a store is
    first imported, so set it before that (run_evals.py gives each eval run its own folder)."""
    return Path(os.getenv("AGENT_DATA_DIR") or Path(__file__).parents[1] / "data")


def connect(path: Path) -> sqlite3.Connection:
    path.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(path, timeout=BUSY_TIMEOUT)
    db.execute("PRAGMA journal_mode=WAL")
    return db


def reseal(db: sqlite3.Connection, table: str, key: str, columns: list[str]) -> int:
    """Mask card numbers in, and re-encrypt with the current AGENT_DATA_KEY, the given text
    columns of every row. Returns the number of rows."""
    rows = db.execute(f"SELECT {key}, {', '.join(columns)} FROM {table}").fetchall()
    for row in rows:
        values = [privacy.protect(privacy.unseal(v)) for v in tuple(row)[1:]]
        db.execute(f"UPDATE {table} SET {', '.join(f'{c} = ?' for c in columns)} WHERE {key} = ?",
                   (*values, row[0]))
    return len(rows)
