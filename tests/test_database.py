"""The storage layer: SQLite by default, Postgres or DynamoDB with AGENT_DATABASE_URL. These tests
run on whichever is set (CI runs the whole suite on all three); TranslateTest is SQL only."""

import os
import tempfile
import threading
import time
import unittest
from unittest.mock import patch

import helpers  # noqa: F401  (with a shared database, each test folder gets its own tables)
from plugaroo import db, storage
from plugaroo.storage import ADDED, Schema, table
from plugaroo.db import Row, translate


class TranslateTest(unittest.TestCase):
    def test_placeholders_json_and_types(self):
        self.assertEqual("SELECT * FROM t WHERE a = %s AND b LIKE 'x%%'",
                         translate("SELECT * FROM t WHERE a = ? AND b LIKE 'x%'"))
        self.assertEqual("SELECT CAST(((meta)::jsonb ->> 'revision') AS INTEGER) FROM c",
                         translate("SELECT CAST(json_extract(meta, '$.revision') AS INTEGER) FROM c"))
        self.assertEqual("CREATE TABLE IF NOT EXISTS t (id BIGSERIAL PRIMARY KEY, at DOUBLE PRECISION, n INTEGER, b BYTEA)",
                         translate("CREATE TABLE IF NOT EXISTS t (id INTEGER PRIMARY KEY, at REAL, n INTEGER, b BLOB)"))
        self.assertEqual("SELECT real_name FROM t", translate("SELECT real_name FROM t"))  # types only in CREATE TABLE

    def test_rows_work_like_sqlite_rows(self):
        row = Row((7, "open"), ["id", "status"])
        self.assertEqual((7, "open", 7, {"id": 7, "status": "open"}), (row[0], row["status"], row["id"], dict(row)))
        self.assertEqual((7, "open"), tuple(row))

    def test_sqlite_is_the_default(self):
        with patch.dict(os.environ, {"AGENT_DATABASE_URL": ""}):
            self.assertEqual((False, False, "rowid"), (db.using_postgres(), db.shared(), db.insert_order()))
        with patch.dict(os.environ, {"AGENT_DATABASE_URL": "postgresql://u@h/d"}):
            self.assertEqual((True, True), (db.using_postgres(), db.shared()))
        with patch.dict(os.environ, {"AGENT_DATABASE_URL": "dynamodb://eu-west-1/bot"}):
            self.assertEqual((False, True), (db.using_postgres(), db.shared()))


class Folder(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(folder.cleanup)
        self.folder = folder.name
        patcher = patch.dict(os.environ, {"AGENT_DATA_DIR": folder.name})
        patcher.start()
        self.addCleanup(patcher.stop)


NOTES = Schema("notes", key=("id",), indexes=("owner",),
               fields={"id": str, "owner": str, "body": str, "n": int, "at": float})
COUNTED = Schema("counted", key=("number",), numbered=True, fields={"number": int, "owner": str})


class TableTest(Folder):
    """What every database must do the same way (see plugaroo/storage/__init__.py)."""

    def setUp(self):
        super().setUp()
        from pathlib import Path
        self.notes = table(NOTES, Path(self.folder, "notes.db"))
        for id, owner, n in (("a", "sam", 1), ("b", "sam", 2), ("c", None, 3)):
            self.assertTrue(self.notes.add({"id": id, "owner": owner, "body": f"note {id}", "n": n, "at": n / 2}))

    def test_add_get_and_find(self):
        self.assertFalse(self.notes.add({"id": "a", "owner": "x", "body": "", "n": 0, "at": 0.0}))  # key taken
        self.assertEqual({"id": "a", "owner": "sam", "body": "note a", "n": 1, "at": 0.5}, self.notes.get({"id": "a"}))
        self.assertIsNone(self.notes.get({"id": "zz"}))
        self.assertEqual(["b", "a"], [r["id"] for r in self.notes.find({"owner": "sam"}, order=("n",), newest_first=True)])
        self.assertEqual(["c"], [r["id"] for r in self.notes.find({"owner": None})])
        self.assertEqual(["a", "b", "c"], [r["id"] for r in self.notes.find(order=(ADDED,))])
        self.assertEqual(["b"], [r["id"] for r in self.notes.find(order=("n",), keep=lambda r: r["n"] % 2 == 0, limit=1)])
        self.assertEqual({"id": "c", "n": 3}, self.notes.find({"id": "c"}, fields=("id", "n"))[0])

    def test_change_only_if(self):
        self.assertTrue(self.notes.change({"id": "a"}, {"n": 5}, only_if={"owner": "sam"}))
        self.assertFalse(self.notes.change({"id": "a"}, {"n": 6}, only_if={"owner": "kim"}))
        self.assertFalse(self.notes.change({"id": "zz"}, {"n": 6}))  # never adds
        self.assertTrue(self.notes.change({"id": "c"}, {"owner": "kim"}, only_if={"owner": None}))
        self.assertFalse(self.notes.change({"id": "a"}, {"n": 7}, only_if_before=("at", 0.5)))
        self.assertTrue(self.notes.change({"id": "a"}, {"n": 7, "body": None}, only_if_before=("at", 0.6)))
        self.assertEqual((7, None), (self.notes.get({"id": "a"})["n"], self.notes.get({"id": "a"})["body"]))

    def test_remove(self):
        self.assertEqual(0, self.notes.remove({"id": "a", "owner": "kim"}))
        self.assertEqual(1, self.notes.remove({"id": "a", "owner": "sam"}))
        self.assertEqual(0, self.notes.remove_before("n", 3, keep={"owner": "sam"}))  # b is kept
        self.assertEqual(1, self.notes.remove_before("n", 4, keep={"owner": "sam"}))  # c
        self.assertEqual(["b"], [r["id"] for r in self.notes.rows()])

    def test_big_values(self):
        big = "x" * 300_000 + "é" * 100_000  # over DynamoDB's 400 KB item limit
        self.assertTrue(self.notes.add({"id": "big", "owner": "sam", "body": big, "n": 9, "at": 1.0}))
        self.assertEqual(big, self.notes.get({"id": "big"})["body"])
        self.assertTrue(self.notes.change({"id": "big"}, {"body": big[::-1]}))
        self.assertEqual(big[::-1], self.notes.find({"owner": "sam"}, order=("n",))[-1]["body"])
        self.assertTrue(self.notes.change({"id": "big"}, {"body": "small"}))
        self.assertEqual("small", self.notes.get({"id": "big"})["body"])
        self.assertEqual(1, self.notes.remove({"id": "big"}))

    def test_numbered(self):
        from pathlib import Path
        counted = table(COUNTED, Path(self.folder, "counted.db"))
        self.assertEqual([1, 2], [counted.add_numbered({"owner": "sam"}) for _ in range(2)])
        self.assertEqual("sam", counted.get({"number": 2})["owner"])


class LeaseTest(Folder):
    """Two servers answering the same chat take turns: here two threads using the leases directly,
    as two processes would (the in-process thread lock is skipped on purpose)."""

    def test_a_second_server_waits_for_the_first(self):
        key, order = f"chat-{time.time()}", []
        token = storage.take_lease(key)

        def other_server():
            t = storage.take_lease(key)
            order.append("other")
            storage.give_back_lease(key, t)

        thread = threading.Thread(target=other_server)
        thread.start()
        time.sleep(0.5)
        order.append("first done")
        storage.give_back_lease(key, token)
        thread.join(5)
        self.assertEqual(["first done", "other"], order)

    def test_a_crashed_server_does_not_block_forever(self):
        key = f"chat-{time.time()}"
        with patch.object(storage, "LEASE_SECONDS", 0.3):
            storage.take_lease(key)  # never given back, as if the server died
            started = time.monotonic()
            storage.give_back_lease(key, storage.take_lease(key))
        self.assertLess(time.monotonic() - started, 3)

    def test_only_the_holder_can_give_it_back(self):
        key = f"chat-{time.time()}"
        token = storage.take_lease(key)
        storage.give_back_lease(key, "not-the-token")
        got = []
        thread = threading.Thread(target=lambda: got.append(storage.take_lease(key)))
        thread.start()
        thread.join(0.5)
        self.assertEqual([], got)  # still held
        storage.give_back_lease(key, token)
        thread.join(5)
        self.assertEqual(1, len(got))
        storage.give_back_lease(key, got[0])


if __name__ == "__main__":
    unittest.main()
