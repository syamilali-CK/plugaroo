"""Tables in SQLite (default) or Postgres (AGENT_DATABASE_URL=postgresql://...), through db.connect."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import closing
from pathlib import Path

from .. import db
from . import ADDED, Schema, Table, Where

_TYPES = {str: "TEXT", int: "INTEGER", float: "REAL"}


class SQLTable(Table):
    def __init__(self, schema: Schema, path: Path):
        super().__init__(schema)
        self.path = path
        self._create()

    def _create(self) -> None:
        schema, path = self.schema, self.path
        if not db.using_postgres():
            path.parent.mkdir(parents=True, exist_ok=True)
        columns = [f"{f} INTEGER PRIMARY KEY" if schema.numbered and f == schema.key[0] else f"{f} {_TYPES[t]}"
                   for f, t in schema.fields.items()]
        if db.using_postgres():
            columns.append("seq BIGSERIAL")  # the order rows were added in (SQLite: rowid)
        if not schema.numbered:
            columns.append(f"PRIMARY KEY ({', '.join(schema.key)})")
        with closing(db.connect(path, rows=True)) as conn, conn:
            conn.execute(f"CREATE TABLE IF NOT EXISTS {schema.name} ({', '.join(columns)})")
            self.added = []  # columns a table from an older version lacked, added now (SQLite only)
            if not db.using_postgres():
                have = {row[1] for row in conn.execute(f"PRAGMA table_info({schema.name})")}
                for f, t in schema.fields.items():
                    if f not in have:
                        conn.execute(f"ALTER TABLE {schema.name} ADD COLUMN {f} {_TYPES[t]}")
                        self.added.append(f)
            for f in schema.indexes:
                conn.execute(f"CREATE INDEX IF NOT EXISTS {schema.name}_{f} ON {schema.name} ({f})")

    def _open(self):
        """A connection that commits when the block ends (rolls back on an error), then closes."""
        conn = self._connect()

        class _Block:
            def __enter__(self):
                conn.__enter__()
                return conn

            def __exit__(self, *exc):
                try:
                    return conn.__exit__(*exc)
                finally:
                    conn.close()

        return _Block()

    def _connect(self):
        if not db.using_postgres() and not self.path.exists():  # the file was deleted meanwhile
            self._create()
        return db.connect(self.path, rows=True)

    @staticmethod
    def _where(where: Where | None) -> tuple[str, list]:
        parts, values = [], []
        for f, v in (where or {}).items():
            if v is None:
                parts.append(f"{f} IS NULL")
            else:
                parts.append(f"{f} = ?")
                values.append(v)
        return " AND ".join(parts), values

    def add(self, record: dict) -> bool:
        names = list(record)
        with self._open() as conn:
            return conn.execute(
                f"INSERT INTO {self.schema.name} ({', '.join(names)}) VALUES ({', '.join('?' * len(names))}) "
                f"ON CONFLICT ({', '.join(self.schema.key)}) DO NOTHING", [record[n] for n in names]).rowcount == 1

    def add_numbered(self, record: dict) -> int:
        names, key = [n for n in record if n != self.schema.key[0]], self.schema.key[0]
        with self._open() as conn:
            return conn.execute(f"INSERT INTO {self.schema.name} ({', '.join(names)}) VALUES "
                                f"({', '.join('?' * len(names))}) RETURNING {key}", [record[n] for n in names]).fetchone()[0]

    def get(self, key: dict) -> dict | None:
        found = self.find(key, limit=1)
        return found[0] if found else None

    def find(self, where: Where | None = None, *, order: tuple[str, ...] = (), newest_first: bool = False,
             limit: int | None = None, fields: tuple[str, ...] = (), keep: Callable[[dict], bool] | None = None) -> list[dict]:
        clause, values = self._where(where)
        direction = " DESC" if newest_first else ""
        sql = (f"SELECT {', '.join(fields or self.schema.fields)} FROM {self.schema.name}" + (f" WHERE {clause}" if clause else "")
               + (" ORDER BY " + ", ".join((db.insert_order() if o == ADDED else o) + direction for o in order) if order else ""))
        if limit is not None and keep is None:
            sql += f" LIMIT {int(limit)}"
        found = []
        with closing(self._connect()) as conn:
            for row in conn.execute(sql, values):
                record = dict(row)
                if keep is None or keep(record):
                    found.append(record)
                    if limit is not None and len(found) >= limit:
                        break
        return found

    def change(self, key: dict, values: dict, *, only_if: Where | None = None,
               only_if_before: tuple[str, object] | None = None) -> bool:
        clause, params = self._where({**key, **(only_if or {})})
        if only_if_before:
            clause += f" AND {only_if_before[0]} < ?"
            params.append(only_if_before[1])
        with self._open() as conn:
            return conn.execute(f"UPDATE {self.schema.name} SET {', '.join(f'{f} = ?' for f in values)} WHERE {clause}",
                                [*values.values(), *params]).rowcount > 0

    def remove(self, where: Where) -> int:
        clause, values = self._where(where)
        with self._open() as conn:
            return conn.execute(f"DELETE FROM {self.schema.name} WHERE {clause}", values).rowcount

    def remove_before(self, field: str, value: object, *, keep: Where | None = None) -> int:
        clause, values = f"{field} < ?", [value]
        if keep:  # rows where every one of these matches stay
            clause += " AND NOT (" + " AND ".join(f"COALESCE({f} = ?, FALSE)" for f in keep) + ")"
            values += list(keep.values())
        with self._open() as conn:
            return conn.execute(f"DELETE FROM {self.schema.name} WHERE {clause}", values).rowcount

    def rows(self) -> Iterator[dict]:
        yield from self.find()
