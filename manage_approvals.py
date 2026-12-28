"""Approve or reject tool calls waiting for a person (see framework/approvals.py).

Usage:
  python manage_approvals.py list [--all]              waiting requests (--all: every request)
  python manage_approvals.py approve N [--note TEXT]   approve request N: the tool runs now
  python manage_approvals.py reject N --note TEXT      reject request N, saying why
  Both take --by NAME (default: your login name), saved with the decision.

The bot tells the customer the outcome the next time they write in that conversation.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from framework import HistoryStore, approvals, privacy
from framework.db import data_dir

HISTORY_DB = data_dir() / "history.db"


def show(entry: dict) -> str:
    lines = [f"#{entry['number']}  {entry['status']:<8}  {entry['tool']}  (agent {entry['agent']}, "
             f"conversation {entry['conversation_id']}, {entry['created_at']})"]
    lines.append(f"    input: {json.dumps(json.loads(entry['input']), ensure_ascii=False)}")
    if entry["decided_by"]:
        lines.append(f"    decided by {entry['decided_by']} at {entry['decided_at']}")
    if entry["note"]:
        lines.append(f"    note: {entry['note']}")
    if entry["result"]:
        lines.append(f"    result: {entry['result']}")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Approve or reject tool calls waiting for a person.")
    commands = parser.add_subparsers(dest="command", required=True)
    list_command = commands.add_parser("list", help="show waiting requests")
    list_command.add_argument("--all", action="store_true", help="show every request, decided ones too")
    approve_command = commands.add_parser("approve", help="approve a request: the tool runs now")
    approve_command.add_argument("number", type=int)
    approve_command.add_argument("--note", default="", help="optional, passed on to the bot")
    reject_command = commands.add_parser("reject", help="reject a request")
    reject_command.add_argument("number", type=int)
    reject_command.add_argument("--note", required=True, help="why, passed on to the bot")
    for command in (approve_command, reject_command):
        command.add_argument("--by", default=None, help="who decided (default: your login name)")
    args = parser.parse_args()

    try:
        if args.command == "list":
            entries = approvals.list_approvals(None if args.all else "pending")
            print("\n\n".join(show(e) for e in entries) if entries else "Nothing waiting.")
            return
        entry = approvals.decide(args.number, args.command == "approve", note=args.note, by=args.by,
                                 store=HistoryStore(HISTORY_DB))
    except (LookupError, privacy.DataKeyError) as e:
        sys.exit(str(e))
    print(show(entry))


if __name__ == "__main__":
    main()
