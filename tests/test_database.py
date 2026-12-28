"""The database layer: SQLite by default, Postgres with AGENT_DATABASE_URL. The whole suite also runs
against Postgres in CI; these are the parts only the database layer has."""

import os
import threading
import time
import unittest
from unittest.mock import patch

from plugaroo import db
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
            self.assertFalse(db.using_postgres())
            self.assertEqual("rowid", db.insert_order())
        with patch.dict(os.environ, {"AGENT_DATABASE_URL": "postgresql://u@h/d"}):
            self.assertTrue(db.using_postgres())


@unittest.skipUnless(db.using_postgres(), "needs AGENT_DATABASE_URL=postgresql://...")
class LeaseTest(unittest.TestCase):
    """Two servers answering the same chat take turns: here two threads using the leases directly,
    as two processes would (the in-process thread lock is skipped on purpose)."""

    def test_a_second_server_waits_for_the_first(self):
        key, order = f"chat-{time.time()}", []
        token = db.take_lease(key)

        def other_server():
            t = db.take_lease(key)
            order.append("other")
            db.give_back_lease(key, t)

        thread = threading.Thread(target=other_server)
        thread.start()
        time.sleep(0.5)
        order.append("first done")
        db.give_back_lease(key, token)
        thread.join(5)
        self.assertEqual(["first done", "other"], order)

    def test_a_crashed_server_does_not_block_forever(self):
        key = f"chat-{time.time()}"
        with patch.object(db, "LEASE_SECONDS", 0.3):
            db.take_lease(key)  # never given back, as if the server died
            started = time.monotonic()
            db.give_back_lease(key, db.take_lease(key))
        self.assertLess(time.monotonic() - started, 3)

    def test_only_the_holder_can_give_it_back(self):
        key = f"chat-{time.time()}"
        token = db.take_lease(key)
        db.give_back_lease(key, "not-the-token")
        got = []
        thread = threading.Thread(target=lambda: got.append(db.take_lease(key)))
        thread.start()
        thread.join(0.5)
        self.assertEqual([], got)  # still held
        db.give_back_lease(key, token)
        thread.join(5)
        self.assertEqual(1, len(got))
        db.give_back_lease(key, got[0])


if __name__ == "__main__":
    unittest.main()
