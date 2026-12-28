"""Look after the user data saved in data/.

Usage:
  python manage_data.py new-key          print a new key for AGENT_DATA_KEY in .env
  python manage_data.py encrypt          encrypt everything saved so far with AGENT_DATA_KEY, and mask
                                         card numbers in it. Also how to change keys: see README
  python manage_data.py delete ID        delete one conversation everywhere: the chat, every
                                         specialist's memory of it, its traces, tasks, approvals and files
  python manage_data.py purge [--days N] delete everything older than N days
                                         (default: AGENT_RETENTION_DAYS from .env)

A connector that saves user data adds itself to stores() below, with the same three functions:
delete_conversation(id), purge(before) and rewrite(). See framework/tasks.py for an example.
"""

from __future__ import annotations

import argparse
import os
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

from framework import HistoryStore, approvals, files, privacy, tasks, tracing
from framework.db import data_dir

HISTORY_DB = data_dir() / "history.db"


def stores() -> dict[str, object]:
    return {"chats": HistoryStore(HISTORY_DB), "traces": tracing, "tasks": tasks,
            "approvals": approvals, "files": files}


def delete(conversation_id: str) -> dict[str, int]:
    return {name: store.delete_conversation(conversation_id) for name, store in stores().items()}


def purge(days: int) -> dict[str, int]:
    before = datetime.now(timezone.utc) - timedelta(days=days)
    return {name: store.purge(before) for name, store in stores().items()}


def encrypt() -> dict[str, int]:
    if not privacy.encryption_on():
        raise privacy.DataKeyError("Set AGENT_DATA_KEY first. Make a key with: python manage_data.py new-key")
    return {name: store.rewrite() for name, store in stores().items()}


def main() -> None:
    parser = argparse.ArgumentParser(description="Look after the customer data saved in data/.")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("new-key", help="print a new key for AGENT_DATA_KEY")
    commands.add_parser("encrypt", help="encrypt and mask everything saved so far")
    delete_command = commands.add_parser("delete", help="delete one conversation everywhere")
    delete_command.add_argument("id")
    purge_command = commands.add_parser("purge", help="delete everything older than N days")
    purge_command.add_argument("--days", type=int, default=None)
    args = parser.parse_args()

    try:
        if args.command == "new-key":
            print(privacy.new_key())
            print("Put it in .env as AGENT_DATA_KEY=... and keep a copy somewhere safe: without it, "
                  "encrypted data can't be read.", file=sys.stderr)
            return
        if args.command == "encrypt":
            counts = encrypt()
        elif args.command == "delete":
            counts = delete(args.id)
        else:
            days = args.days if args.days is not None else int(os.getenv("AGENT_RETENTION_DAYS", "0") or 0)
            if days <= 0:
                sys.exit("Give --days N, or set AGENT_RETENTION_DAYS in .env")
            counts = purge(days)
    except privacy.DataKeyError as e:
        sys.exit(str(e))
    print(", ".join(f"{name}: {count}" for name, count in counts.items()) + " rows")


if __name__ == "__main__":
    main()
