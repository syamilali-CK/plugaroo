"""The database every store uses: SQLite files in data/ (the default), or one Postgres database
shared by several servers (set AGENT_DATABASE_URL=postgresql://...; pip install "plugaroo[postgres]").

Stores write plain SQL with ? placeholders and call connect(path) for each piece of work. With
SQLite, path is the store's file; WAL mode lets readers carry on while someone writes, and a writer
waits its turn (up to BUSY_TIMEOUT). With Postgres, path is ignored: every store is a table in the
one database, connections come from a pool, and the few SQLite words the stores use are translated
here (placeholders, json_extract, column types). Rows work like sqlite3.Row on both.
"""

from __future__ import annotations

import atexit
import os
import re
import sqlite3
import threading
import time
from contextlib import closing
from pathlib import Path

BUSY_TIMEOUT = 15  # seconds


def data_dir() -> Path:
    """Where the SQLite files live: AGENT_DATA_DIR, or data/ in the folder you run from. Read on
    every use, so it can be changed at any time (`plugaroo evals` gives each run its own folder)."""
    return Path(os.getenv("AGENT_DATA_DIR") or Path.cwd() / "data")


def database_url() -> str:
    return os.getenv("AGENT_DATABASE_URL", "").strip()


def using_postgres() -> bool:
    return database_url().startswith(("postgres://", "postgresql://"))


def shared() -> bool:
    """True when the data lives in a database several servers can share (not SQLite files)."""
    return bool(database_url())


def schema(path: Path) -> str:
    """The Postgres schema the stores' tables live in (AGENT_DATABASE_SCHEMA, default public). The
    tests give each test its own, from the path."""
    return os.getenv("AGENT_DATABASE_SCHEMA") or "public"


def insert_order() -> str:
    """The column that keeps the order rows were added in."""
    return "seq" if using_postgres() else "rowid"


def connect(path: Path, rows: bool = False):
    """A connection for one piece of work: use it as `with closing(connect(p)) as db, db:` (the
    inner `with` is one transaction). rows=True: rows can be read by column name too."""
    if using_postgres():
        return _Postgres(schema(path), rows)
    path.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(path, timeout=BUSY_TIMEOUT)
    db.execute("PRAGMA journal_mode=WAL")
    if rows:
        db.row_factory = sqlite3.Row
    return db


# --- Postgres ------------------------------------------------------------------------------------

_pools: dict[str, object] = {}
_pools_guard = threading.Lock()
_ready: set[tuple[str, str]] = set()  # (schema, statement) of CREATE ... IF NOT EXISTS already run


def _pool():
    url = database_url()
    with _pools_guard:
        pool = _pools.get(url)
        if pool is None:
            try:
                from psycopg_pool import ConnectionPool
            except ImportError:
                raise ImportError('AGENT_DATABASE_URL is a Postgres database: pip install "plugaroo[postgres]"') from None
            size = int(os.getenv("AGENT_DATABASE_POOL", "10"))
            pool = _pools[url] = ConnectionPool(url, min_size=1, max_size=size, timeout=BUSY_TIMEOUT,
                                                kwargs={"autocommit": False}, open=True)
            if len(_pools) == 1:
                atexit.register(close_pools)  # its threads must stop before Python does
        return pool


def close_pools() -> None:
    """Close every Postgres connection (at shutdown, or in tests)."""
    with _pools_guard:
        pools = list(_pools.values())
        _pools.clear()
    for pool in pools:
        pool.close()


_JSON_FIELD = re.compile(r"json_extract\((\w+), '\$\.(\w+)'\)")
_TYPES = ((re.compile(r"\bINTEGER PRIMARY KEY\b"), "BIGSERIAL PRIMARY KEY"),
          (re.compile(r"\bREAL\b"), "DOUBLE PRECISION"), (re.compile(r"\bBLOB\b"), "BYTEA"))


def translate(sql: str) -> str:
    """SQLite SQL as the stores write it, in Postgres's words."""
    sql = sql.replace("%", "%%").replace("?", "%s")  # the stores never put ? or % inside quotes
    sql = _JSON_FIELD.sub(r"((\1)::jsonb ->> '\2')", sql)
    if sql.lstrip().upper().startswith("CREATE TABLE"):
        for pattern, replacement in _TYPES:
            sql = pattern.sub(replacement, sql)
    return sql


class Row(tuple):
    """A row like sqlite3.Row: by position, or by column name (row["id"], dict(row))."""

    def __new__(cls, values, names):
        row = super().__new__(cls, values)
        row._names = names
        return row

    def __getitem__(self, key):
        if isinstance(key, str):
            return tuple.__getitem__(self, self._names.index(key))
        return tuple.__getitem__(self, key)

    def keys(self):
        return list(self._names)


class _Cursor:
    def __init__(self, cursor, rows: bool):
        self.cursor, self.rows = cursor, rows
        self.rowcount = cursor.rowcount

    def _wrap(self, values):
        if values is None:
            return None
        values = tuple(bytes(v) if isinstance(v, memoryview) else v for v in values)
        return Row(values, [c.name for c in self.cursor.description]) if self.rows else values

    def fetchone(self):
        return self._wrap(self.cursor.fetchone()) if self.cursor.description else None

    def fetchall(self):
        return [self._wrap(v) for v in self.cursor.fetchall()] if self.cursor.description else []

    def __iter__(self):
        return iter(self.fetchall())


class _Postgres:
    """One pooled connection, used like a sqlite3 connection by the stores."""

    def __init__(self, schema: str, rows: bool):
        self.pool, self.schema, self.rows = _pool(), schema, rows
        self.conn = self.pool.getconn()
        try:
            if schema != "public":
                with self.conn.cursor() as cursor:
                    cursor.execute(f'CREATE SCHEMA IF NOT EXISTS "{schema}"')
                    cursor.execute(f'SET search_path TO "{schema}"')
                self.conn.commit()
            else:
                with self.conn.cursor() as cursor:
                    cursor.execute("SET search_path TO public")
                self.conn.commit()
        except BaseException:
            self.close()
            raise

    def execute(self, sql: str, params=()):
        if sql.lstrip().upper().startswith("CREATE"):
            return self._create(sql)
        cursor = self.conn.cursor()
        cursor.execute(translate(sql), tuple(params))
        return _Cursor(cursor, self.rows)

    def _create(self, sql: str):
        """CREATE ... IF NOT EXISTS: run once per process, in its own transaction, so two servers
        starting together don't trip over each other."""
        import psycopg

        key = (self.schema, sql)
        if key not in _ready:
            try:
                with self.conn.cursor() as cursor:
                    cursor.execute(translate(sql))
                self.conn.commit()
            except (psycopg.errors.UniqueViolation, psycopg.errors.DuplicateTable, psycopg.errors.DuplicateObject):
                self.conn.rollback()  # another server created it at the same moment
            _ready.add(key)
        return _Cursor(self.conn.cursor(), self.rows)

    def commit(self) -> None:
        self.conn.commit()

    def __enter__(self):
        return self

    def __exit__(self, kind, *_):
        if kind is None:
            self.conn.commit()
        else:
            self.conn.rollback()
        return False

    def close(self) -> None:
        if self.conn is not None:
            try:
                self.conn.rollback()  # reads leave a transaction open
            finally:
                self.pool.putconn(self.conn)
                self.conn = None
