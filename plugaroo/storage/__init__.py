"""Where the stores keep their records: one small interface, several databases.

Each store (conversations, tasks, approvals, files, traces) declares its table once as a Schema
and works through a Table: eight operations, nothing database-specific. Pick the database with
AGENT_DATABASE_URL:

  (unset)                       SQLite files in data/                      plugaroo/storage/sql.py
  postgresql://user@host/db     one Postgres database for many servers     plugaroo/storage/sql.py
  dynamodb://REGION/PREFIX      DynamoDB tables named PREFIX_<table>       plugaroo/storage/dynamodb.py

To add a database: write a Table subclass with these eight operations, and return it from table()
below for its URL scheme. The stores, agents and tools don't change.
"""

from __future__ import annotations

import threading
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from secrets import token_hex

from .. import db, privacy


@dataclass(frozen=True)
class Schema:
    name: str
    key: tuple[str, ...]  # the fields that identify a record
    fields: dict[str, type]  # every field, key included: str, int or float
    numbered: bool = False  # the key is one int field the database assigns (add_numbered)
    indexes: tuple[str, ...] = ()  # fields often searched by: an index where the database has them

    def __post_init__(self):
        assert set(self.key) <= set(self.fields) and set(self.indexes) <= set(self.fields), self.name


Where = dict[str, object]  # field -> value it must equal (None: the field is empty)
ADDED = "_added"  # in find(order=...): the order records were added in


class Table:
    """The eight operations a store needs. Values are str, int, float or None."""

    def __init__(self, schema: Schema):
        self.schema = schema

    def add(self, record: dict) -> bool:
        """Add a record; False (and nothing added) if one with the same key exists."""
        raise NotImplementedError

    def add_numbered(self, record: dict) -> int:
        """Add a record to a numbered table; returns the number it was given."""
        raise NotImplementedError

    def get(self, key: dict) -> dict | None:
        raise NotImplementedError

    def find(self, where: Where | None = None, *, order: tuple[str, ...] = (), newest_first: bool = False,
             limit: int | None = None, fields: tuple[str, ...] = (),
             keep: Callable[[dict], bool] | None = None) -> list[dict]:
        """Records matching `where` (and the `keep` test, if given), sorted by `order` (smallest or
        oldest first, unless newest_first), at most `limit`; only `fields`, if given."""
        raise NotImplementedError

    def change(self, key: dict, values: dict, *, only_if: Where | None = None,
               only_if_before: tuple[str, object] | None = None) -> bool:
        """Set fields of an existing record, only if its fields equal `only_if` (and the field in
        `only_if_before` is below the value). Atomic. False if no record matched."""
        raise NotImplementedError

    def remove(self, where: Where) -> int:
        """Delete matching records; returns how many."""
        raise NotImplementedError

    def remove_before(self, field: str, value: object, *, keep: Where | None = None) -> int:
        """Delete records whose `field` is below `value`, except those matching `keep`."""
        raise NotImplementedError

    def rows(self) -> Iterator[dict]:
        """Every record (for re-encrypting everything)."""
        raise NotImplementedError


_tables: dict[tuple, Table] = {}
_guard = threading.Lock()


def table(schema: Schema, path: Path) -> Table:
    """The store's table in the configured database. `path` is its SQLite file; other databases
    ignore it, apart from keeping each test's records apart."""
    url = db.database_url()
    if url.startswith("dynamodb://"):
        from .dynamodb import DynamoTable

        key = (url, schema.name, db.schema(path))
        with _guard:
            if key not in _tables:
                _tables[key] = DynamoTable(schema, url, db.schema(path))
            return _tables[key]
    from .sql import SQLTable

    key = (url, schema.name, str(Path(path).resolve()) if not db.using_postgres() else db.schema(path))
    with _guard:
        if key not in _tables:
            _tables[key] = SQLTable(schema, Path(path))
        return _tables[key]


# --- Taking turns across servers ----------------------------------------------------------------

LEASE_SECONDS = 600  # a turn longer than this lets another server in (the revision check still guards the save)
_LEASES = Schema("conversation_locks", key=("key",), fields={"key": str, "token": str, "expires_at": float})


def take_lease(key: str) -> str:
    """Wait until no other server holds `key`, then hold it; returns the token to give it back with.
    Nothing is held open while waiting or holding. Servers' clocks should agree (NTP)."""
    leases = table(_LEASES, db.data_dir() / "locks.db")
    token, wait = token_hex(8), 0.05
    while True:
        expires = time.time() + LEASE_SECONDS
        if (leases.add({"key": key, "token": token, "expires_at": expires})
                or leases.change({"key": key}, {"token": token, "expires_at": expires},
                                 only_if_before=("expires_at", time.time()))):
            return token
        time.sleep(wait)
        wait = min(wait * 2, 0.5)


def give_back_lease(key: str, token: str) -> None:
    table(_LEASES, db.data_dir() / "locks.db").remove({"key": key, "token": token})


def reseal(table: Table, fields: list[str]) -> int:
    """Mask card numbers in, and re-encrypt with the current AGENT_DATA_KEY, these fields of every
    record. Returns the number of records."""
    count = 0
    for record in table.rows():
        table.change({k: record[k] for k in table.schema.key},
                     {f: privacy.protect(privacy.unseal(record[f])) for f in fields})
        count += 1
    return count
