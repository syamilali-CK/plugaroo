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
from secrets import token_hex

from . import privacy

BUSY_TIMEOUT = 15  # seconds


def data_dir() -> Path:
    """Where the SQLite files live: AGENT_DATA_DIR, or data/ in the folder you run from. Read on
    every use, so it can be changed at any time (`plugaroo evals` gives each run its own folder)."""
    return Path(os.getenv("AGENT_DATA_DIR") or Path.cwd() / "data")


def database_url() -> str:
    return os.getenv("AGENT_DATABASE_URL", "").strip()


def using_postgres() -> bool:
    return database_url().startswith(("postgres://", "postgresql://"))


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


# --- Taking turns across servers (Postgres) ------------------------------------------------------

LEASE_SECONDS = 600  # a turn longer than this lets another server in (the revision check still guards the save)
_NOW = "EXTRACT(EPOCH FROM clock_timestamp())"  # the database's clock, the same for every server


def _leases():
    db = connect(data_dir() / "locks.db")
    db.execute("CREATE TABLE IF NOT EXISTS conversation_locks (key TEXT PRIMARY KEY, token TEXT, expires_at REAL)")
    return db


def take_lease(key: str) -> str:
    """Wait until no other server holds `key`, then hold it. Returns the token to give it back with.
    No connection is held while waiting or while holding it."""
    token, wait = token_hex(8), 0.05
    while True:
        with closing(_leases()) as db, db:
            got = db.execute(
                f"INSERT INTO conversation_locks (key, token, expires_at) VALUES (?, ?, {_NOW} + ?) "
                f"ON CONFLICT (key) DO UPDATE SET token = excluded.token, expires_at = excluded.expires_at "
                f"WHERE conversation_locks.expires_at < {_NOW} RETURNING key",
                (key, token, LEASE_SECONDS)).fetchone()
        if got:
            return token
        time.sleep(wait)
        wait = min(wait * 2, 0.5)


def give_back_lease(key: str, token: str) -> None:
    with closing(_leases()) as db, db:
        db.execute("DELETE FROM conversation_locks WHERE key = ? AND token = ?", (key, token))


def reseal(db: sqlite3.Connection, table: str, key: str, columns: list[str]) -> int:
    """Mask card numbers in, and re-encrypt with the current AGENT_DATA_KEY, the given text
    columns of every row. Returns the number of rows."""
    rows = db.execute(f"SELECT {key}, {', '.join(columns)} FROM {table}").fetchall()
    for row in rows:
        values = [privacy.protect(privacy.unseal(v)) for v in tuple(row)[1:]]
        db.execute(f"UPDATE {table} SET {', '.join(f'{c} = ?' for c in columns)} WHERE {key} = ?",
                   (*values, row[0]))
    return len(rows)
